use std::collections::VecDeque;

use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::allocator::{waste, BlockAllocator, BlockId, RequestId};

pub use crate::allocator::TokenId;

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
    id: RequestId,
    ns: u64,
    tokens: Vec<TokenId>,
    prompt_len: usize,
    max_new_tokens: usize,
    position: usize,
    published: usize,
    planned: usize,
    finished: bool,
    admitted: bool,
}

#[derive(Debug, Serialize)]
pub struct Extend {
    pub id: RequestId,
    pub tokens: Vec<TokenId>,
    pub position: usize,
    pub sample: bool,
    pub blocks: Vec<BlockId>,
    pub max_new_tokens: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub prompt: Vec<TokenId>,
}

#[derive(Debug, Serialize)]
pub struct Decode {
    pub id: RequestId,
    pub token: TokenId,
    pub position: usize,
    pub blocks: Vec<BlockId>,
    pub max_draft: usize,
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
    prefix_cache: bool,
    prefill_chunk: usize,
    speculative_k: usize,
    counters: Counters,
}

#[derive(Default)]
pub struct Counters {
    pub admissions: u64,
    pub prefix_hits: u64,
    pub prompt_tokens: u64,
    pub cached_prompt_tokens: u64,
    pub preemptions: u64,
}

impl Scheduler {
    pub fn new(
        allocator: BlockAllocator,
        max_batch: usize,
        max_queue: usize,
        prefix_cache: bool,
        prefill_chunk: usize,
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
            prefix_cache,
            prefill_chunk,
            speculative_k: 0,
            counters: Counters::default(),
        })
    }

    pub fn with_speculative(mut self, k: usize) -> Self {
        self.speculative_k = k;
        self
    }

    pub fn submit(&mut self, request: Request) -> Result<(), SchedulerError> {
        self.submit_namespaced(request, 0)
    }

    pub fn submit_namespaced(&mut self, request: Request, ns: u64) -> Result<(), SchedulerError> {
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
            .any(|r| r.id == request.id)
        {
            return Err(SchedulerError::Duplicate(request.id));
        }
        self.waiting.push_back(Scheduled {
            id: request.id,
            ns,
            tokens: request.prompt,
            prompt_len,
            max_new_tokens: request.max_new_tokens,
            position: 0,
            published: 0,
            planned: 0,
            finished: false,
            admitted: false,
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
        self.running.iter().map(|r| r.id)
    }

    pub fn waiting_ids(&self) -> impl Iterator<Item = RequestId> + '_ {
        self.waiting.iter().map(|r| r.id)
    }

    pub fn allocator(&self) -> &BlockAllocator {
        &self.allocator
    }

    pub fn has_work(&self) -> bool {
        self.waiting() != 0 || self.running() != 0
    }

    pub fn cancel(&mut self, id: RequestId) -> bool {
        if let Some(index) = self.waiting.iter().position(|r| r.id == id) {
            self.waiting.remove(index);
        } else if let Some(index) = self.running.iter().position(|r| r.id == id) {
            self.running.remove(index);
            self.allocator.free(id).unwrap();
        } else {
            return false;
        }
        true
    }

    pub fn abort_all(&mut self) {
        self.waiting.clear();
        for request in self.running.drain(..) {
            self.allocator.free(request.id).unwrap();
        }
        self.allocator.clear_cache();
    }

    pub fn counters(&self) -> &Counters {
        &self.counters
    }

    pub fn plan(&mut self) -> (Vec<Decode>, Vec<Extend>) {
        let mut decode = Vec::new();
        let preemptions = self.counters.preemptions;
        let mut index = 0;
        while index < self.running.len() {
            let request = &mut self.running[index];
            if request.tokens.len() <= request.prompt_len
                || request.position != request.tokens.len() - 1
            {
                index += 1;
                continue;
            }
            let generated = request.tokens.len() - request.prompt_len;
            let remaining = request.max_new_tokens - generated;
            let mut max_draft = self.speculative_k.min(remaining - 1);
            if self
                .allocator
                .append_tokens(request.id, 1 + max_draft)
                .is_err()
            {
                if max_draft > 0 && self.allocator.append_tokens(request.id, 1).is_ok() {
                    max_draft = 0;
                } else {
                    let mut victim = self.running.pop().unwrap();
                    self.allocator.free(victim.id).unwrap();
                    victim.position = 0;
                    victim.published = 0;
                    victim.planned = 0;
                    self.waiting.push_front(victim);
                    self.counters.preemptions += 1;
                    continue;
                }
            }
            decode.push(Decode {
                id: request.id,
                token: *request.tokens.last().unwrap(),
                position: request.position,
                blocks: self.allocator.block_table(request.id).unwrap().to_vec(),
                max_draft,
            });
            request.position += 1 + max_draft;
            request.planned = 1 + max_draft;
            index += 1;
        }

        let mut extend = Vec::new();
        if self.counters.preemptions != preemptions {
            return (decode, extend);
        }
        let decode_tokens: usize = decode.iter().map(|entry| 1 + entry.max_draft).sum();
        let mut budget = if self.prefill_chunk == 0 {
            usize::MAX
        } else {
            self.prefill_chunk.saturating_sub(decode_tokens)
        };
        // A partial prefill keeps its place ahead of new arrivals.
        for request in &mut self.running {
            let chunk = request
                .prefill_end()
                .saturating_sub(request.position)
                .min(budget);
            if chunk == 0 {
                continue;
            }
            if self.allocator.append_tokens(request.id, chunk).is_err() {
                return (decode, extend);
            }
            extend.push(request.extend(chunk, &self.allocator, self.speculative_k > 0));
            budget -= chunk;
        }
        while budget > 0 && self.running.len() < self.max_batch {
            let Some(request) = self.waiting.front() else {
                break;
            };
            let end = request.prefill_end();
            let prefix = if self.prefix_cache {
                self.allocator
                    .prefix(request.ns, &request.tokens[..end - 1])
            } else {
                Vec::new()
            };
            let position = prefix.len() * self.allocator.block_size();
            let chunk = (end - position).min(budget);
            if !self.allocator.admit(request.id, request.ns, prefix, chunk) {
                break;
            }
            let mut request = self.waiting.pop_front().unwrap();
            if !request.admitted {
                self.counters.admissions += 1;
                self.counters.prefix_hits += u64::from(position != 0);
                self.counters.prompt_tokens += request.prompt_len as u64;
                self.counters.cached_prompt_tokens += position as u64;
                request.admitted = true;
            }
            request.position = position;
            request.published = position;
            extend.push(request.extend(chunk, &self.allocator, self.speculative_k > 0));
            self.running.push(request);
            budget -= chunk;
        }
        (decode, extend)
    }

    pub fn accept(&mut self, id: RequestId, token: TokenId, stop: bool) -> Option<FinishReason> {
        self.accept_many(id, &[token], stop)
    }

    pub fn accept_many(
        &mut self,
        id: RequestId,
        tokens: &[TokenId],
        stop: bool,
    ) -> Option<FinishReason> {
        assert!(!tokens.is_empty());
        let request = self.running.iter_mut().find(|r| r.id == id).unwrap();
        if request.planned > 0 {
            assert!(tokens.len() <= request.planned);
            let rollback = request.planned - tokens.len();
            if rollback > 0 {
                request.position -= rollback;
                self.allocator
                    .truncate(request.id, request.position)
                    .unwrap();
            }
            request.planned = 0;
        } else {
            assert_eq!(tokens.len(), 1);
        }
        request.tokens.extend_from_slice(tokens);
        assert!(request.tokens.len() - request.prompt_len <= request.max_new_tokens);
        let reason = if stop {
            FinishReason::Stop
        } else if request.tokens.len() - request.prompt_len == request.max_new_tokens {
            FinishReason::Length
        } else {
            return None;
        };
        request.finished = true;
        Some(reason)
    }

    pub fn finish_step(&mut self) -> StepStats {
        if self.prefix_cache {
            for request in &mut self.running {
                self.allocator.publish(
                    request.id,
                    &request.tokens[..request.position],
                    request.published,
                );
                request.published = request.position;
            }
        }
        let stats = self.allocator.stats();
        let slots = self.running.iter().map(Scheduled::contiguous_slots).sum();
        let logical_tokens =
            stats.live_tokens + stats.shared_references * self.allocator.block_size();
        let result = StepStats {
            batch_size: self.running.len(),
            blocks_in_use: stats.blocks_in_use,
            live_tokens: stats.live_tokens,
            kv_waste: stats.kv_waste(),
            contiguous_waste: waste(slots, logical_tokens),
        };
        self.running.retain(|request| {
            if request.finished {
                self.allocator.free(request.id).unwrap();
            }
            !request.finished
        });
        result
    }

    pub fn check_invariants(&self) {
        self.allocator.check_invariants();
        for request in &self.running {
            assert_eq!(self.allocator.num_tokens(request.id), Ok(request.position));
            assert!(request.position <= request.tokens.len());
        }
        for request in &self.waiting {
            assert!(self.allocator.block_table(request.id).is_err());
            assert_eq!(request.position, 0);
        }
    }
}

impl Scheduled {
    fn contiguous_slots(&self) -> usize {
        self.prompt_len + (self.max_new_tokens - 1)
    }

    fn prefill_end(&self) -> usize {
        self.tokens.len() - usize::from(self.tokens.len() > self.prompt_len)
    }

    fn extend(&mut self, chunk: usize, allocator: &BlockAllocator, send_prompt: bool) -> Extend {
        let position = self.position;
        self.position += chunk;
        let sample = self.position == self.prompt_len && self.tokens.len() == self.prompt_len;
        let prompt = if sample && send_prompt {
            self.tokens[..self.prompt_len].to_vec()
        } else {
            Vec::new()
        };
        Extend {
            id: self.id,
            tokens: self.tokens[position..self.position].to_vec(),
            position,
            sample,
            blocks: allocator.block_table(self.id).unwrap().to_vec(),
            max_new_tokens: self.max_new_tokens,
            prompt,
        }
    }
}
