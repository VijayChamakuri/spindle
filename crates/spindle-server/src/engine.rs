//! A single engine thread owns the scheduler and worker step order.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;
use spindle_core::allocator::{BlockAllocator, RequestId};
use spindle_core::scheduler::{FinishReason, Request, Scheduler, SchedulerError, StepStats};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use crate::config::Config;
use crate::metrics::Metrics;
use crate::worker::{PrefillEntry, Prepared, StepOutput, Worker, WorkerStep, WorkerToken};

type EventReceiver = mpsc::UnboundedReceiver<Event>;
const MAX_STEP_SAMPLES: usize = 4096;

pub(crate) enum Event {
    Token(WorkerToken),
    Finish(FinishReason),
    Failed,
}

enum Command {
    Submit(Box<Submission>),
    Cancel(RequestId),
    Shutdown,
}

struct Submission {
    request: Request,
    caller: Caller,
    accepted: oneshot::Sender<Result<(), SchedulerError>>,
}

struct Caller {
    events: mpsc::UnboundedSender<Event>,
    enqueued: Instant,
    stop: Vec<String>,
}

#[derive(Clone)]
pub(crate) struct Engine {
    commands: mpsc::UnboundedSender<Command>,
    ids: Arc<AtomicU64>,
}

pub(crate) struct Ticket {
    id: RequestId,
    commands: mpsc::UnboundedSender<Command>,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let _ = self.commands.send(Command::Cancel(self.id));
    }
}

#[derive(Serialize)]
pub(crate) struct WorkerTiming {
    total_ns: u64,
    compute_ns: u64,
}

#[derive(Serialize)]
pub(crate) struct StepSample {
    stats: StepStats,
    wall_ns: u64,
    scheduler_ns: u64,
    calls: Vec<WorkerTiming>,
}

pub(crate) type Samples = Arc<Mutex<VecDeque<StepSample>>>;

impl Engine {
    pub fn start(
        config: &Config,
        metrics: Metrics,
        samples: Option<Samples>,
    ) -> Result<(Self, JoinHandle<()>), Box<dyn std::error::Error>> {
        let (commands, incoming) = mpsc::unbounded_channel();
        let blocks = BlockAllocator::new(config.kv_num_blocks, config.kv_block_size, 1)?;
        let scheduler = Scheduler::new(blocks, config.max_batch, config.max_queue)?;
        metrics.kv_total.set(config.kv_num_blocks as i64);
        let worker = Worker::new(config.worker_url.clone())?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let owner = Owner {
            scheduler,
            worker,
            session: Uuid::new_v4(),
            callers: HashMap::new(),
            drops: Vec::new(),
            metrics,
            samples,
        };
        let thread = thread::Builder::new()
            .name("spindle-engine".into())
            .spawn(move || runtime.block_on(owner.run(incoming)))?;
        Ok((
            Self {
                commands,
                ids: Arc::new(AtomicU64::new(0)),
            },
            thread,
        ))
    }

    pub fn submit(
        &self,
        prepared: Prepared,
    ) -> (
        Ticket,
        oneshot::Receiver<Result<(), SchedulerError>>,
        EventReceiver,
    ) {
        let id = self.ids.fetch_add(1, Ordering::Relaxed);
        let (events, incoming) = mpsc::unbounded_channel();
        let (accepted, confirmation) = oneshot::channel();
        let submission = Submission {
            request: Request {
                id,
                prompt: prepared.prompt,
                max_new_tokens: prepared.max_new_tokens,
            },
            caller: Caller {
                events,
                enqueued: Instant::now(),
                stop: prepared.stop,
            },
            accepted,
        };
        let _ = self.commands.send(Command::Submit(Box::new(submission)));
        let ticket = Ticket {
            id,
            commands: self.commands.clone(),
        };
        (ticket, confirmation, incoming)
    }

    pub fn shutdown(&self) {
        let _ = self.commands.send(Command::Shutdown);
    }
}

struct Owner {
    scheduler: Scheduler,
    worker: Worker,
    session: Uuid,
    callers: HashMap<RequestId, Caller>,
    drops: Vec<RequestId>,
    metrics: Metrics,
    samples: Option<Samples>,
}

impl Owner {
    async fn run(mut self, mut incoming: mpsc::UnboundedReceiver<Command>) {
        'running: loop {
            if !self.scheduler.has_work() {
                self.flush_drops().await;
                match incoming.recv().await {
                    Some(command) if !matches!(command, Command::Shutdown) => self.apply(command),
                    _ => break,
                }
            }
            for _ in 0..incoming.len() {
                match incoming.try_recv() {
                    Ok(Command::Shutdown) => break 'running,
                    Ok(command) => self.apply(command),
                    Err(_) => break,
                }
            }
            if self.scheduler.has_work() && self.step().await.is_err() {
                tracing::warn!("worker step failed");
                self.fail_all();
                // A new session drops any decoder state from a partially executed call.
                self.session = Uuid::new_v4();
                self.drops.clear();
            }
        }
        incoming.close();
        self.fail_all();
        self.flush_drops().await;
    }

    fn apply(&mut self, command: Command) {
        match command {
            Command::Submit(submission) => {
                let Submission {
                    request,
                    caller,
                    accepted,
                } = *submission;
                if caller.events.is_closed() || accepted.is_closed() {
                    return;
                }
                let id = request.id;
                let result = self.scheduler.submit(request);
                if result.is_ok() {
                    self.callers.insert(id, caller);
                }
                if accepted.send(result).is_err() {
                    self.cancel(id);
                }
            }
            Command::Cancel(id) => self.cancel(id),
            Command::Shutdown => unreachable!("the command loop handles shutdown"),
        }
        self.observe_state();
    }

    fn cancel(&mut self, id: RequestId) {
        let was_running = self.scheduler.allocator().block_table(id).is_ok();
        if self.scheduler.cancel(id) {
            self.callers.remove(&id);
            if was_running {
                self.drops.push(id);
            }
        }
    }

    fn fail_all(&mut self) {
        self.drops.extend(self.scheduler.running_ids());
        self.scheduler.abort_all();
        for (_, caller) in self.callers.drain() {
            let _ = caller.events.send(Event::Failed);
        }
        self.observe_state();
    }

    async fn flush_drops(&mut self) {
        if !self.drops.is_empty() && self.forward(&[], &[]).await.is_err() {
            self.session = Uuid::new_v4();
            self.drops.clear();
        }
    }

    async fn step(&mut self) -> Result<(), ()> {
        let wall_started = Instant::now();
        let prefill = self.scheduler.prefill();
        let mut scheduler_time = wall_started.elapsed();
        let capture = self.samples.is_some();
        let mut calls = Vec::new();
        let mut finished = Vec::new();
        if !prefill.is_empty() {
            let prefill: Vec<_> = prefill
                .into_iter()
                .map(|entry| {
                    let caller = self.callers.get_mut(&entry.id).expect("admitted caller");
                    self.metrics
                        .queue
                        .observe(caller.enqueued.elapsed().as_secs_f64());
                    PrefillEntry {
                        input: entry,
                        stop: std::mem::take(&mut caller.stop),
                    }
                })
                .collect();
            self.observe_state();
            let (output, timing) = self.forward(&prefill, &[]).await?;
            if capture {
                calls.push(timing);
            }
            scheduler_time += self.accept_tokens(
                prefill.iter().map(|entry| entry.input.id),
                output,
                &mut finished,
            )?;
        }

        let decode_started = Instant::now();
        let decode = self.scheduler.decode();
        scheduler_time += decode_started.elapsed();
        if !decode.is_empty() {
            self.observe_state();
            let (output, timing) = self.forward(&[], &decode).await?;
            if capture {
                calls.push(timing);
            }
            scheduler_time +=
                self.accept_tokens(decode.iter().map(|entry| entry.id), output, &mut finished)?;
        }

        let stats_started = Instant::now();
        let stats = self.scheduler.finish_step();
        scheduler_time += stats_started.elapsed();
        self.metrics.batch.observe(stats.batch_size as f64);
        self.observe_state();
        if let Some(samples) = &self.samples {
            let sample = StepSample {
                stats,
                wall_ns: nanos(wall_started.elapsed()),
                scheduler_ns: nanos(scheduler_time),
                calls,
            };
            let mut samples = samples.lock().expect("step samples lock");
            if samples.len() == MAX_STEP_SAMPLES {
                samples.pop_front();
            }
            samples.push_back(sample);
        }
        // Publish the terminal result only after the scheduler releases its KV.
        for (id, reason) in finished {
            self.drops.push(id);
            let caller = self.callers.remove(&id).expect("finished caller");
            let _ = caller.events.send(Event::Finish(reason));
        }
        Ok(())
    }

    fn accept_tokens(
        &mut self,
        mut expected_ids: impl ExactSizeIterator<Item = RequestId>,
        output: StepOutput,
        finished: &mut Vec<(RequestId, FinishReason)>,
    ) -> Result<Duration, ()> {
        if expected_ids.len() != output.tokens.len()
            || !expected_ids
                .by_ref()
                .eq(output.tokens.iter().map(|token| token.id))
        {
            return Err(());
        }
        self.metrics.tokens.inc_by(output.tokens.len() as u64);
        let mut scheduler_time = Duration::ZERO;
        for token in output.tokens {
            let started = Instant::now();
            let id = token.id;
            if let Some(reason) = self
                .scheduler
                .accept(id, token.token, token.eos || token.stop)
            {
                finished.push((id, reason));
            }
            scheduler_time += started.elapsed();
            let _ = self.callers[&id].events.send(Event::Token(token));
        }
        Ok(scheduler_time)
    }

    async fn forward(
        &mut self,
        prefill: &[PrefillEntry],
        decode: &[spindle_core::scheduler::Decode],
    ) -> Result<(StepOutput, WorkerTiming), ()> {
        let session = self.session.simple().to_string();
        let request = WorkerStep {
            session: &session,
            prefill,
            decode,
            drop: &self.drops,
        };
        let started = Instant::now();
        let output = self.worker.step(&request).await.map_err(|_| ())?;
        let total = started.elapsed();
        self.drops.clear();
        if !prefill.is_empty() || !decode.is_empty() {
            self.metrics
                .worker_step
                .with_label_values(&["total"])
                .observe(total.as_secs_f64());
            self.metrics
                .worker_step
                .with_label_values(&["compute"])
                .observe(output.compute_ns as f64 / 1e9);
        }
        let timing = WorkerTiming {
            total_ns: nanos(total),
            compute_ns: output.compute_ns,
        };
        Ok((output, timing))
    }

    fn observe_state(&self) {
        self.metrics.running.set(self.scheduler.running() as i64);
        self.metrics.waiting.set(self.scheduler.waiting() as i64);
        self.metrics
            .kv_in_use
            .set(self.scheduler.allocator().stats().blocks_in_use as i64);
    }
}

fn nanos(duration: Duration) -> u64 {
    duration
        .as_nanos()
        .try_into()
        .expect("duration fits in u64 nanoseconds")
}
