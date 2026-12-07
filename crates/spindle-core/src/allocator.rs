//! FIFO block ownership and token-to-slot mapping.

use std::collections::{HashMap, HashSet, VecDeque};

use thiserror::Error;

pub type RequestId = u64;
pub type BlockId = usize;
pub const DEFAULT_BLOCKS: usize = 1024;
pub const DEFAULT_BLOCK_SIZE: usize = 16;
const RECENT_FREES: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum AllocatorError {
    #[error("pool dimensions must be positive and fit in usize")]
    InvalidPool,
    #[error("request {0} already holds blocks")]
    Duplicate(RequestId),
    #[error("request {0} holds no blocks")]
    Unknown(RequestId),
    #[error("request {0} was already freed")]
    DoubleFree(RequestId),
    #[error("request {0} exceeds the available KV blocks")]
    OutOfBlocks(RequestId),
    #[error("positions outside request {0}")]
    InvalidRange(RequestId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BlockStats {
    pub blocks_total: usize,
    pub blocks_in_use: usize,
    pub blocks_free: usize,
    pub live_tokens: usize,
    pub allocated_slots: usize,
    pub bytes_per_slot: usize,
}

impl BlockStats {
    pub fn allocated_bytes(self) -> usize {
        self.allocated_slots * self.bytes_per_slot
    }

    pub fn live_bytes(self) -> usize {
        self.live_tokens * self.bytes_per_slot
    }

    pub fn kv_waste(self) -> f64 {
        waste(self.allocated_slots, self.live_tokens)
    }
}

pub(crate) fn waste(reserved: usize, live: usize) -> f64 {
    if reserved == 0 {
        0.0
    } else {
        (reserved - live) as f64 / reserved as f64
    }
}

struct Allocation {
    blocks: Vec<BlockId>,
    tokens: usize,
}

pub struct BlockAllocator {
    free: VecDeque<BlockId>,
    owners: Vec<Option<RequestId>>,
    allocations: HashMap<RequestId, Allocation>,
    recent: VecDeque<RequestId>,
    freed: HashSet<RequestId>,
    block_size: usize,
    bytes_per_slot: usize,
    live_tokens: usize,
}

impl Default for BlockAllocator {
    fn default() -> Self {
        Self::new(DEFAULT_BLOCKS, DEFAULT_BLOCK_SIZE, 1).expect("valid default pool")
    }
}

impl BlockAllocator {
    pub fn new(
        num_blocks: usize,
        block_size: usize,
        bytes_per_slot: usize,
    ) -> Result<Self, AllocatorError> {
        let bytes = num_blocks
            .checked_mul(block_size)
            .and_then(|slots| slots.checked_mul(bytes_per_slot));
        if bytes.is_none_or(|bytes| bytes == 0) {
            return Err(AllocatorError::InvalidPool);
        }
        Ok(Self {
            free: (0..num_blocks).collect(),
            owners: vec![None; num_blocks],
            allocations: HashMap::new(),
            recent: VecDeque::new(),
            freed: HashSet::new(),
            block_size,
            bytes_per_slot,
            live_tokens: 0,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.owners.len()
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn allocate(&mut self, id: RequestId, tokens: usize) -> Result<&[BlockId], AllocatorError> {
        if self.allocations.contains_key(&id) {
            return Err(AllocatorError::Duplicate(id));
        }
        let needed = tokens.div_ceil(self.block_size);
        if needed > self.free.len() {
            return Err(AllocatorError::OutOfBlocks(id));
        }
        if self.freed.remove(&id) {
            self.recent.retain(|&freed| freed != id);
        }
        let blocks = take_blocks(&mut self.free, &mut self.owners, id, needed).collect();
        self.allocations.insert(id, Allocation { blocks, tokens });
        self.live_tokens += tokens;
        Ok(&self.allocations[&id].blocks)
    }

    pub fn append_tokens(
        &mut self,
        id: RequestId,
        tokens: usize,
    ) -> Result<&[BlockId], AllocatorError> {
        let missing = self.missing(id);
        let entry = self.allocations.get_mut(&id).ok_or(missing)?;
        let count = entry
            .tokens
            .checked_add(tokens)
            .ok_or(AllocatorError::OutOfBlocks(id))?;
        let previous = entry.blocks.len();
        let extra = count.div_ceil(self.block_size) - previous;
        if extra > self.free.len() {
            return Err(AllocatorError::OutOfBlocks(id));
        }
        entry
            .blocks
            .extend(take_blocks(&mut self.free, &mut self.owners, id, extra));
        entry.tokens = count;
        self.live_tokens += tokens;
        Ok(&entry.blocks[previous..])
    }

    pub fn free(&mut self, id: RequestId) -> Result<Vec<BlockId>, AllocatorError> {
        let entry = self
            .allocations
            .remove(&id)
            .ok_or_else(|| self.missing(id))?;
        for &block in &entry.blocks {
            debug_assert_eq!(self.owners[block], Some(id));
            self.owners[block] = None;
            self.free.push_back(block);
        }
        self.live_tokens -= entry.tokens;
        if self.recent.len() == RECENT_FREES {
            self.freed
                .remove(&self.recent.pop_front().expect("history has entries"));
        }
        self.recent.push_back(id);
        self.freed.insert(id);
        Ok(entry.blocks)
    }

    fn missing(&self, id: RequestId) -> AllocatorError {
        if self.freed.contains(&id) {
            AllocatorError::DoubleFree(id)
        } else {
            AllocatorError::Unknown(id)
        }
    }

    pub fn block_table(&self, id: RequestId) -> Result<&[BlockId], AllocatorError> {
        self.allocations
            .get(&id)
            .map(|entry| entry.blocks.as_slice())
            .ok_or_else(|| self.missing(id))
    }

    pub fn num_tokens(&self, id: RequestId) -> Result<usize, AllocatorError> {
        self.allocations
            .get(&id)
            .map(|entry| entry.tokens)
            .ok_or_else(|| self.missing(id))
    }

    pub fn slots(
        &self,
        id: RequestId,
        start: usize,
        count: usize,
    ) -> Result<(Vec<BlockId>, Vec<usize>), AllocatorError> {
        let entry = self.allocations.get(&id).ok_or_else(|| self.missing(id))?;
        let end = start.checked_add(count).filter(|&end| end <= entry.tokens);
        let end = end.ok_or(AllocatorError::InvalidRange(id))?;
        Ok((start..end)
            .map(|p| (entry.blocks[p / self.block_size], p % self.block_size))
            .unzip())
    }

    pub fn stats(&self) -> BlockStats {
        let blocks_total = self.num_blocks();
        let blocks_free = self.free.len();
        let blocks_in_use = blocks_total - blocks_free;
        BlockStats {
            blocks_total,
            blocks_in_use,
            blocks_free,
            live_tokens: self.live_tokens,
            allocated_slots: blocks_in_use * self.block_size,
            bytes_per_slot: self.bytes_per_slot,
        }
    }

    pub fn check_invariants(&self) {
        let mut seen = vec![false; self.num_blocks()];
        for (&owner, entry) in &self.allocations {
            assert_eq!(entry.blocks.len(), entry.tokens.div_ceil(self.block_size));
            assert!(!self.freed.contains(&owner));
            for &block in &entry.blocks {
                assert_eq!(self.owners[block], Some(owner));
                assert!(!std::mem::replace(&mut seen[block], true));
            }
        }
        for &block in &self.free {
            assert_eq!(self.owners[block], None);
            assert!(!std::mem::replace(&mut seen[block], true));
        }
        assert!(seen.into_iter().all(|present| present));
        assert_eq!(
            self.live_tokens,
            self.allocations.values().map(|e| e.tokens).sum()
        );
        assert!(self.recent.len() <= RECENT_FREES);
        assert_eq!(self.freed, self.recent.iter().copied().collect());
        assert_eq!(self.freed.len(), self.recent.len());
    }
}

fn take_blocks<'a>(
    free: &'a mut VecDeque<BlockId>,
    owners: &'a mut [Option<RequestId>],
    id: RequestId,
    count: usize,
) -> impl Iterator<Item = BlockId> + 'a {
    free.drain(..count).inspect(move |&block| {
        debug_assert_eq!(owners[block], None);
        owners[block] = Some(id);
    })
}
