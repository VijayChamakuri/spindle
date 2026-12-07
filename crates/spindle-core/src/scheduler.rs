//! One owner drives each scheduler. The two forward phases preserve Python's
//! prefill-then-decode order, including the first decode for newly admitted requests.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::allocator::{waste, BlockAllocator, BlockId, RequestId};

pub type TokenId = u32;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum SchedulerError {
    #[error("max_batch_size and max_queue must be positive")]
    InvalidLimits,
    #[error("prompt_ids must not be empty and max_new_tokens must be positive")]
    InvalidRequest,
    #[error("request {0} is already queued or running")]
    Duplicate(RequestId),
    #[error("request needs up to {needed} KV blocks; the pool has {total}")]
    RequestTooLarge { needed: usize, total: usize },
    #[error("the waiting queue is full ({0} requests)")]
    QueueFull(usize),
}

#[derive(Debug)]
pub struct Request {
    pub id: RequestId,
    pub prompt: Vec<TokenId>,
    pub max_new_tokens: usize,
}

struct Scheduled {
    request: Request,
    prompt_len: usize,
    reservation: usize,
    generated: usize,
    last_token: TokenId,
    finished: bool,
}

#[derive(Debug, Serialize)]
pub struct Prefill {
    pub id: RequestId,
    pub prompt: Vec<TokenId>,
    pub blocks: Vec<BlockId>,
    pub max_new_tokens: usize,
}

#[derive(Debug, Serialize)]
pub struct Decode {
    pub id: RequestId,
    pub token: TokenId,
    pub position: usize,
    pub blocks: Vec<BlockId>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct StepStats {
    pub batch_size: usize,
    pub blocks_in_use: usize,
    pub live_tokens: usize,
    pub kv_waste: f64,
    pub contiguous_waste: f64,
}

pub struct Scheduler {
    allocator: BlockAllocator,
    max_batch: usize,
    max_queue: usize,
    waiting: VecDeque<Scheduled>,
    running: Vec<Scheduled>,
    reserved_blocks: usize,
    contiguous_slots: usize,
    finished: Vec<RequestId>,
}

impl Scheduler {
    pub fn new(
        allocator: BlockAllocator,
        max_batch: usize,
        max_queue: usize,
    ) -> Result<Self, SchedulerError> {
        if max_batch == 0 || max_queue == 0 {
            return Err(SchedulerError::InvalidLimits);
        }
        Ok(Self {
            allocator,
            max_batch,
            max_queue,
            waiting: VecDeque::new(),
            running: Vec::new(),
            reserved_blocks: 0,
            contiguous_slots: 0,
            finished: Vec::new(),
        })
    }

    pub fn submit(&mut self, request: Request) -> Result<(), SchedulerError> {
        let prompt_len = request.prompt.len();
        if prompt_len == 0 || request.max_new_tokens == 0 {
            return Err(SchedulerError::InvalidRequest);
        }
        let reservation = prompt_len
            .saturating_add(request.max_new_tokens)
            .div_ceil(self.allocator.block_size());
        if reservation > self.allocator.num_blocks() {
            return Err(SchedulerError::RequestTooLarge {
                needed: reservation,
                total: self.allocator.num_blocks(),
            });
        }
        if self.waiting.len() >= self.max_queue {
            return Err(SchedulerError::QueueFull(self.max_queue));
        }
        if self
            .waiting
            .iter()
            .chain(&self.running)
            .any(|r| r.request.id == request.id)
        {
            return Err(SchedulerError::Duplicate(request.id));
        }
        self.waiting.push_back(Scheduled {
            request,
            prompt_len,
            reservation,
            generated: 0,
            last_token: 0,
            finished: false,
        });
        Ok(())
    }

    pub fn running(&self) -> usize {
        self.running.len()
    }

    pub fn waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn running_ids(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.running.iter().map(|r| r.request.id)
    }

    pub fn waiting_ids(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.waiting.iter().map(|r| r.request.id)
    }

    pub fn allocator(&self) -> &BlockAllocator {
        &self.allocator
    }

    pub fn has_work(&self) -> bool {
        self.waiting() != 0 || self.running() != 0
    }

    /// Cancel between steps. A request that already finished has nothing to cancel.
    pub fn cancel(&mut self, id: RequestId) -> bool {
        if let Some(index) = self.waiting.iter().position(|r| r.request.id == id) {
            self.waiting.remove(index);
        } else if let Some(index) = self.running.iter().position(|r| r.request.id == id) {
            self.release(index);
        } else {
            return false;
        }
        true
    }

    pub fn abort_all(&mut self) {
        self.waiting.clear();
        self.finished.clear();
        while !self.running.is_empty() {
            self.release(0);
        }
    }

    /// Admit in FIFO order, stopping at the first reservation that does not fit.
    pub fn prefill(&mut self) -> Vec<Prefill> {
        let mut entries = Vec::new();
        while self.running.len() < self.max_batch {
            let Some(next) = self.waiting.front() else {
                break;
            };
            if next.reservation > self.allocator.num_blocks() - self.reserved_blocks {
                break;
            }
            let mut request = self.waiting.pop_front().expect("waiting request");
            let id = request.request.id;
            let blocks = self
                .allocator
                .allocate(id, request.prompt_len)
                .expect("admission reserved these blocks")
                .to_vec();
            entries.push(Prefill {
                id,
                prompt: std::mem::take(&mut request.request.prompt),
                blocks,
                max_new_tokens: request.request.max_new_tokens,
            });
            self.reserved_blocks += request.reservation;
            self.contiguous_slots += request.contiguous_slots();
            self.running.push(request);
        }
        entries
    }

    /// Prepare the next input slot for every request still decoding.
    pub fn decode(&mut self) -> Vec<Decode> {
        let mut entries = Vec::with_capacity(self.running.len());
        for request in &self.running {
            if request.finished {
                continue;
            }
            let id = request.request.id;
            let position = request.prompt_len + request.generated - 1;
            self.allocator
                .append_tokens(id, 1)
                .expect("admission reserved this block");
            entries.push(Decode {
                id,
                token: request.last_token,
                position,
                blocks: self
                    .allocator
                    .block_table(id)
                    .expect("running request")
                    .to_vec(),
            });
        }
        entries
    }

    /// Accept a forward result. The worker decides EOS and stop-string matches.
    pub fn accept(&mut self, id: RequestId, token: TokenId, stop: bool) -> Option<FinishReason> {
        let request = self
            .running
            .iter_mut()
            .find(|r| r.request.id == id && !r.finished)
            .expect("forward result must match a running request");
        request.generated += 1;
        request.last_token = token;
        let reason = if stop {
            FinishReason::Stop
        } else if request.generated == request.request.max_new_tokens {
            FinishReason::Length
        } else {
            return None;
        };
        request.finished = true;
        self.finished.push(id);
        Some(reason)
    }

    /// Sample after writes and release finished requests in forward-result order.
    pub fn finish_step(&mut self) -> StepStats {
        let stats = self.allocator.stats();
        let result = StepStats {
            batch_size: self.running.len(),
            blocks_in_use: stats.blocks_in_use,
            live_tokens: stats.live_tokens,
            kv_waste: stats.kv_waste(),
            contiguous_waste: waste(self.contiguous_slots, stats.live_tokens),
        };
        let mut finished = std::mem::take(&mut self.finished);
        for id in finished.drain(..) {
            let index = self
                .running
                .iter()
                .position(|r| r.request.id == id)
                .expect("finished request");
            self.release(index);
        }
        self.finished = finished;
        result
    }

    pub fn check_invariants(&self) {
        self.allocator.check_invariants();
        let blocks = self.allocator.stats().blocks_in_use;
        assert!(blocks <= self.reserved_blocks);
        assert!(self.reserved_blocks <= self.allocator.num_blocks());
        assert_eq!(
            self.reserved_blocks,
            self.running.iter().map(|r| r.reservation).sum()
        );
        assert_eq!(
            self.contiguous_slots,
            self.running.iter().map(Scheduled::contiguous_slots).sum()
        );
        for r in &self.running {
            let table = self
                .allocator
                .block_table(r.request.id)
                .expect("running request");
            assert!(table.len() <= r.reservation);
        }
    }

    fn release(&mut self, index: usize) {
        let request = self.running.remove(index);
        self.allocator
            .free(request.request.id)
            .expect("one allocation per running request");
        self.reserved_blocks -= request.reservation;
        self.contiguous_slots -= request.contiguous_slots();
    }
}

impl Scheduled {
    fn contiguous_slots(&self) -> usize {
        self.prompt_len + self.request.max_new_tokens - 1
    }
}
