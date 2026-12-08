//! A single engine thread owns the scheduler and worker step order.

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde::Serialize;
use serde_json::Value;
use spindle_core::allocator::{BlockAllocator, RequestId};
use spindle_core::scheduler::{
    Decode, FinishReason, Request, Scheduler, SchedulerError, StepStats,
};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;

use crate::config::Config;
use crate::metrics::Metrics;
use crate::worker::{
    ExtendEntry, PrepareError, Prepared, StepOutput, Worker, WorkerStep, WorkerToken,
};

type EventReceiver = mpsc::UnboundedReceiver<Event>;
const MAX_STEP_SAMPLES: usize = 4096;

pub(crate) enum Event {
    Token(WorkerToken),
    Finish(FinishReason),
    Failed,
}

pub(crate) enum SubmitError {
    Scheduler(SchedulerError),
    ModelNotFound(String),
}

enum Command {
    Submit(Box<Submission>),
    Cancel(RequestId),
    RegisterAdapter {
        name: String,
        reply: oneshot::Sender<bool>,
    },
    UnloadAdapter {
        name: String,
        reply: oneshot::Sender<Result<Value, PrepareError>>,
    },
    ListAdapters(oneshot::Sender<Vec<String>>),
    Shutdown,
}

struct Submission {
    request: Request,
    caller: Caller,
    accepted: oneshot::Sender<Result<(), SubmitError>>,
}

struct Caller {
    events: mpsc::UnboundedSender<Event>,
    enqueued: Option<Instant>,
    stop: Vec<String>,
    json_schema: Option<Value>,
    tool_schemas: Option<Vec<Value>>,
    adapter: Option<String>,
    ignore_eos: bool,
    sampling: Option<Value>,
}

struct AdapterState {
    ns: u64,
    draining: bool,
    waiters: Vec<oneshot::Sender<Result<Value, PrepareError>>>,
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
        speculative_k: usize,
        initial_adapters: Vec<String>,
        metrics: Metrics,
        samples: Option<Samples>,
    ) -> Result<(Self, JoinHandle<()>), Box<dyn std::error::Error>> {
        let (commands, incoming) = mpsc::unbounded_channel();
        let blocks = BlockAllocator::new(config.kv_num_blocks, config.kv_block_size, 1)?;
        let scheduler = Scheduler::new(
            blocks,
            config.max_batch,
            config.max_queue,
            config.prefix_cache,
            config.prefill_chunk,
        )?
        .with_speculative(speculative_k);
        metrics.kv_total.set(config.kv_num_blocks as i64);
        metrics.kv_free.set(config.kv_num_blocks as i64);
        let worker = Worker::new(config.worker_url.clone())?;
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let mut adapters = HashMap::new();
        let mut next_ns = 1u64;
        for name in initial_adapters {
            adapters.insert(
                name,
                AdapterState {
                    ns: next_ns,
                    draining: false,
                    waiters: Vec::new(),
                },
            );
            next_ns += 1;
        }
        let owner = Owner {
            scheduler,
            worker,
            session: Uuid::new_v4(),
            callers: HashMap::new(),
            drops: Vec::new(),
            adapters,
            next_ns,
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
        oneshot::Receiver<Result<(), SubmitError>>,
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
                enqueued: Some(Instant::now()),
                stop: prepared.stop,
                json_schema: prepared.json_schema,
                tool_schemas: prepared.tool_schemas,
                adapter: prepared.adapter,
                ignore_eos: prepared.ignore_eos,
                sampling: prepared.sampling,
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

    pub async fn register_adapter(&self, name: String) -> Result<bool, ()> {
        let (reply, rx) = oneshot::channel();
        self.commands
            .send(Command::RegisterAdapter { name, reply })
            .map_err(|_| ())?;
        rx.await.map_err(|_| ())
    }

    pub async fn unload_adapter(&self, name: String) -> Result<Value, PrepareError> {
        let (reply, rx) = oneshot::channel();
        self.commands
            .send(Command::UnloadAdapter { name, reply })
            .map_err(|_| PrepareError::Unavailable)?;
        rx.await.map_err(|_| PrepareError::Unavailable)?
    }

    pub async fn list_adapters(&self) -> Vec<String> {
        let (reply, rx) = oneshot::channel();
        if self.commands.send(Command::ListAdapters(reply)).is_err() {
            return Vec::new();
        }
        rx.await.unwrap_or_default()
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
    adapters: HashMap<String, AdapterState>,
    next_ns: u64,
    metrics: Metrics,
    samples: Option<Samples>,
}

impl Owner {
    async fn run(mut self, mut incoming: mpsc::UnboundedReceiver<Command>) {
        'running: loop {
            if !self.scheduler.has_work() {
                self.flush_drops().await;
                self.finish_draining_adapters().await;
                match incoming.recv().await {
                    Some(command) if !matches!(command, Command::Shutdown) => {
                        self.apply(command).await
                    }
                    _ => break,
                }
            }
            for _ in 0..incoming.len() {
                match incoming.try_recv() {
                    Ok(Command::Shutdown) => break 'running,
                    Ok(command) => self.apply(command).await,
                    Err(_) => break,
                }
            }
            if self.scheduler.has_work() && self.step().await.is_err() {
                tracing::warn!("worker step failed");
                self.fail_all();
                self.session = Uuid::new_v4();
                self.drops.clear();
            }
            self.finish_draining_adapters().await;
        }
        incoming.close();
        self.fail_all();
        self.flush_drops().await;
    }

    async fn apply(&mut self, command: Command) {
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
                let ns = match &caller.adapter {
                    None => 0,
                    Some(name) => match self.adapters.get(name) {
                        Some(state) if !state.draining => state.ns,
                        _ => {
                            let _ = accepted.send(Err(SubmitError::ModelNotFound(name.clone())));
                            return;
                        }
                    },
                };
                let id = request.id;
                let result = self
                    .scheduler
                    .submit_namespaced(request, ns)
                    .map_err(SubmitError::Scheduler);
                if result.is_ok() {
                    self.callers.insert(id, caller);
                }
                if accepted.send(result).is_err() {
                    self.cancel(id);
                }
            }
            Command::Cancel(id) => self.cancel(id),
            Command::RegisterAdapter { name, reply } => {
                let ok = if self.adapters.contains_key(&name) {
                    false
                } else {
                    let ns = self.next_ns;
                    self.next_ns += 1;
                    self.adapters.insert(
                        name,
                        AdapterState {
                            ns,
                            draining: false,
                            waiters: Vec::new(),
                        },
                    );
                    true
                };
                let _ = reply.send(ok);
            }
            Command::UnloadAdapter { name, reply } => {
                if let Some(state) = self.adapters.get_mut(&name) {
                    state.draining = true;
                    state.waiters.push(reply);
                    self.finish_draining_adapters().await;
                } else {
                    let body = serde_json::json!({"error": {"message": format!("adapter '{name}' is not loaded"), "type": "invalid_request_error", "param": "name", "code": null}});
                    let _ = reply.send(Err(PrepareError::Rejected(
                        reqwest::StatusCode::NOT_FOUND,
                        body,
                    )));
                }
            }
            Command::ListAdapters(reply) => {
                let mut names: Vec<_> = self
                    .adapters
                    .iter()
                    .filter(|(_, st)| !st.draining)
                    .map(|(name, _)| name.clone())
                    .collect();
                names.sort();
                let _ = reply.send(names);
            }
            Command::Shutdown => unreachable!("the command loop handles shutdown"),
        }
        self.observe_state();
    }

    async fn finish_draining_adapters(&mut self) {
        let ready: Vec<String> = self
            .adapters
            .iter()
            .filter(|(name, st)| {
                st.draining
                    && !self
                        .callers
                        .values()
                        .any(|c| c.adapter.as_deref() == Some(name.as_str()))
            })
            .map(|(name, _)| name.clone())
            .collect();
        for name in ready {
            let state = self.adapters.remove(&name).unwrap();
            let result = self.worker.unload_adapter(&name).await;
            for waiter in state.waiters {
                let _ = waiter.send(match &result {
                    Ok(v) => Ok(v.clone()),
                    Err(PrepareError::Rejected(s, b)) => Err(PrepareError::Rejected(*s, b.clone())),
                    Err(PrepareError::Unavailable) => Err(PrepareError::Unavailable),
                });
            }
        }
    }

    fn cancel(&mut self, id: RequestId) {
        if self.scheduler.cancel(id) {
            self.callers.remove(&id);
            self.drops.push(id);
        }
    }

    fn fail_all(&mut self) {
        self.drops.extend(self.callers.keys().copied());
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
        let (decode, extend) = self.scheduler.plan();
        let mut scheduler_time = wall_started.elapsed();
        let mut calls = Vec::new();
        let mut finished = Vec::new();
        let extend: Vec<_> = extend
            .into_iter()
            .map(|entry| {
                let caller = self.callers.get_mut(&entry.id).unwrap();
                if let Some(enqueued) = caller.enqueued.take() {
                    self.metrics.queue.observe(enqueued.elapsed().as_secs_f64());
                }
                let (stop, json_schema, tool_schemas, sampling) = if entry.sample {
                    (
                        std::mem::take(&mut caller.stop),
                        caller.json_schema.take(),
                        caller.tool_schemas.take(),
                        caller.sampling.take(),
                    )
                } else {
                    (Vec::new(), None, None, None)
                };
                ExtendEntry {
                    input: entry,
                    stop,
                    json_schema,
                    tool_schemas,
                    adapter: caller.adapter.clone(),
                    ignore_eos: caller.ignore_eos,
                    sampling,
                }
            })
            .collect();
        self.observe_state();
        let (output, timing) = self.forward(&extend, &decode).await?;
        if self.samples.is_some() {
            calls.push(timing);
        }
        scheduler_time += self.accept_tokens(
            decode.iter().map(|entry| entry.id).chain(
                extend
                    .iter()
                    .filter(|entry| entry.input.sample)
                    .map(|entry| entry.input.id),
            ),
            output,
            &mut finished,
        )?;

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
        for (id, reason) in finished {
            self.drops.push(id);
            let caller = self.callers.remove(&id).expect("finished caller");
            let _ = caller.events.send(Event::Finish(reason));
        }
        Ok(())
    }

    fn accept_tokens(
        &mut self,
        expected_ids: impl Iterator<Item = RequestId>,
        output: StepOutput,
        finished: &mut Vec<(RequestId, FinishReason)>,
    ) -> Result<Duration, ()> {
        self.metrics.spec_drafted.inc_by(output.spec_drafted);
        self.metrics.spec_accepted.inc_by(output.spec_accepted);
        let mut scheduler_time = Duration::ZERO;
        let mut cursor = output.tokens.into_iter().peekable();
        for id in expected_ids {
            let mut group = Vec::new();
            while let Some(token) = cursor.next_if(|token| token.id == id) {
                group.push(token);
            }
            if group.is_empty() {
                return Err(());
            }
            let started = Instant::now();
            let ids: Vec<_> = group.iter().map(|token| token.token).collect();
            let stop = group.last().is_some_and(|token| token.eos || token.stop);
            if let Some(reason) = self.scheduler.accept_many(id, &ids, stop) {
                finished.push((id, reason));
            }
            scheduler_time += started.elapsed();
            self.metrics.tokens.inc_by(group.len() as u64);
            for token in group {
                let _ = self.callers[&id].events.send(Event::Token(token));
            }
        }
        if cursor.peek().is_some() {
            return Err(());
        }
        Ok(scheduler_time)
    }

    async fn forward(
        &mut self,
        extend: &[ExtendEntry],
        decode: &[Decode],
    ) -> Result<(StepOutput, WorkerTiming), ()> {
        let session = self.session.simple().to_string();
        let request = WorkerStep {
            session: &session,
            extend,
            decode,
            drop: &self.drops,
        };
        let started = Instant::now();
        let output = self.worker.step(&request).await.map_err(|_| ())?;
        let total = started.elapsed();
        self.drops.clear();
        if !extend.is_empty() || !decode.is_empty() {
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
        let stats = self.scheduler.allocator().stats();
        self.metrics.kv_in_use.set(stats.blocks_in_use as i64);
        self.metrics.kv_cached.set(stats.blocks_cached as i64);
        self.metrics.kv_free.set(stats.blocks_free as i64);
        self.metrics.kv_shared.set(stats.shared_references as i64);
        let counts = self.scheduler.counters();
        for (counter, value) in [
            (&self.metrics.admissions, counts.admissions),
            (&self.metrics.prefix_hits, counts.prefix_hits),
            (&self.metrics.prompt_tokens, counts.prompt_tokens),
            (
                &self.metrics.cached_prompt_tokens,
                counts.cached_prompt_tokens,
            ),
            (&self.metrics.preemptions, counts.preemptions),
        ] {
            counter.inc_by(value - counter.get());
        }
    }
}

fn nanos(duration: Duration) -> u64 {
    duration
        .as_nanos()
        .try_into()
        .expect("duration fits in u64 nanoseconds")
}
