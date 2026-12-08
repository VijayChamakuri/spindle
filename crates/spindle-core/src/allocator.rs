use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use thiserror::Error;

pub type RequestId = u64;
pub type BlockId = usize;
pub type TokenId = u32;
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
    pub blocks_cached: usize,
    pub shared_references: usize,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum RadixParent {
    Root(u64),
    Block(BlockId),
}

struct Allocation {
    blocks: Vec<BlockId>,
    tokens: usize,
    ns: u64,
}

struct Cached {
    parent: RadixParent,
    tokens: Vec<TokenId>,
    used: u64,
}

pub struct BlockAllocator {
    free: VecDeque<BlockId>,
    refs: Vec<usize>,
    cached: Vec<Option<Cached>>,
    radix: HashMap<RadixParent, HashMap<Vec<TokenId>, BlockId>>,
    evictable: BTreeSet<(u64, BlockId)>,
    clock: u64,
    owned: usize,
    shared: usize,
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
            refs: vec![0; num_blocks],
            cached: (0..num_blocks).map(|_| None).collect(),
            radix: HashMap::new(),
            evictable: BTreeSet::new(),
            clock: 0,
            owned: 0,
            shared: 0,
            allocations: HashMap::new(),
            recent: VecDeque::new(),
            freed: HashSet::new(),
            block_size,
            bytes_per_slot,
            live_tokens: 0,
        })
    }

    pub fn num_blocks(&self) -> usize {
        self.refs.len()
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn allocate(&mut self, id: RequestId, tokens: usize) -> Result<&[BlockId], AllocatorError> {
        if self.allocations.contains_key(&id) {
            return Err(AllocatorError::Duplicate(id));
        }
        if !self.make_room(tokens.div_ceil(self.block_size)) {
            return Err(AllocatorError::OutOfBlocks(id));
        }
        self.insert(id, 0, Vec::new());
        self.append_tokens(id, tokens)?;
        self.block_table(id)
    }

    pub(crate) fn prefix(&self, ns: u64, tokens: &[TokenId]) -> Vec<BlockId> {
        let mut blocks = Vec::new();
        for chunk in tokens.chunks_exact(self.block_size) {
            let parent = blocks
                .last()
                .copied()
                .map_or(RadixParent::Root(ns), RadixParent::Block);
            let Some(block) = self.radix.get(&parent).and_then(|edges| edges.get(chunk)) else {
                break;
            };
            blocks.push(*block);
        }
        blocks
    }

    pub(crate) fn admit(
        &mut self,
        id: RequestId,
        ns: u64,
        prefix: Vec<BlockId>,
        chunk: usize,
    ) -> bool {
        let idle = prefix
            .iter()
            .filter(|&&block| self.refs[block] == 0)
            .count();
        if chunk.div_ceil(self.block_size) + idle > self.num_blocks() - self.owned {
            return false;
        }
        self.insert(id, ns, prefix);
        self.append_tokens(id, chunk).unwrap();
        true
    }

    fn insert(&mut self, id: RequestId, ns: u64, blocks: Vec<BlockId>) {
        if self.freed.remove(&id) {
            self.recent.retain(|&freed| freed != id);
        }
        let tokens = blocks.len() * self.block_size;
        for &block in &blocks {
            self.retain(block);
        }
        self.live_tokens += tokens;
        self.allocations
            .insert(id, Allocation { blocks, tokens, ns });
    }

    pub fn append_tokens(
        &mut self,
        id: RequestId,
        tokens: usize,
    ) -> Result<&[BlockId], AllocatorError> {
        let entry = self.allocations.get(&id).ok_or_else(|| self.missing(id))?;
        let count = entry
            .tokens
            .checked_add(tokens)
            .ok_or(AllocatorError::OutOfBlocks(id))?;
        let previous = entry.blocks.len();
        let extra = count.div_ceil(self.block_size) - previous;
        if !self.make_room(extra) {
            return Err(AllocatorError::OutOfBlocks(id));
        }
        let entry = self.allocations.get_mut(&id).unwrap();
        for block in self.free.drain(..extra) {
            self.refs[block] = 1;
            entry.blocks.push(block);
        }
        self.owned += extra;
        entry.tokens = count;
        self.live_tokens += tokens;
        Ok(&entry.blocks[previous..])
    }

    pub fn truncate(&mut self, id: RequestId, tokens: usize) -> Result<(), AllocatorError> {
        let Some(entry) = self.allocations.get_mut(&id) else {
            return Err(self.missing(id));
        };
        if tokens > entry.tokens {
            return Err(AllocatorError::InvalidRange(id));
        }
        let keep = tokens.div_ceil(self.block_size);
        let removed: Vec<_> = entry.blocks.drain(keep..).collect();
        self.live_tokens -= entry.tokens - tokens;
        entry.tokens = tokens;
        for block in removed {
            self.release(block);
        }
        Ok(())
    }

    pub(crate) fn publish(&mut self, id: RequestId, tokens: &[TokenId], start: usize) {
        let ns = self.allocations[&id].ns;
        for index in start / self.block_size..tokens.len() / self.block_size {
            let blocks = &self.allocations[&id].blocks;
            let parent = index
                .checked_sub(1)
                .map_or(RadixParent::Root(ns), |previous| {
                    RadixParent::Block(blocks[previous])
                });
            let block = blocks[index];
            let offset = index * self.block_size;
            let key = &tokens[offset..offset + self.block_size];
            let edges = self.radix.entry(parent).or_default();
            if let Some(&existing) = edges.get(key) {
                self.retain(existing);
                self.release(block);
                self.allocations.get_mut(&id).unwrap().blocks[index] = existing;
            } else {
                edges.insert(key.to_vec(), block);
                self.cached[block] = Some(Cached {
                    parent,
                    tokens: key.to_vec(),
                    used: 0,
                });
            }
        }
    }

    fn retain(&mut self, block: BlockId) {
        let node = self.cached[block].as_ref().unwrap();
        if self.refs[block] == 0 {
            self.evictable.remove(&(node.used, block));
            self.owned += 1;
        } else {
            self.shared += 1;
        }
        self.refs[block] += 1;
    }

    fn release(&mut self, block: BlockId) {
        self.refs[block] -= 1;
        if self.refs[block] != 0 {
            self.shared -= 1;
        } else {
            self.owned -= 1;
            if let Some(node) = &mut self.cached[block] {
                self.clock += 1;
                node.used = self.clock;
                if !self.radix.contains_key(&RadixParent::Block(block)) {
                    self.evictable.insert((node.used, block));
                }
            } else {
                self.free.push_back(block);
            }
        }
    }

    fn make_room(&mut self, needed: usize) -> bool {
        if needed > self.num_blocks() - self.owned {
            return false;
        }
        while self.free.len() < needed {
            self.evict();
        }
        true
    }

    fn evict(&mut self) {
        let (_, block) = self.evictable.pop_first().unwrap();
        let node = self.cached[block].take().unwrap();
        let edges = self.radix.get_mut(&node.parent).unwrap();
        edges.remove(&node.tokens);
        if edges.is_empty() {
            self.radix.remove(&node.parent);
        }
        if let RadixParent::Block(parent) = node.parent {
            if self.refs[parent] == 0 && !self.radix.contains_key(&RadixParent::Block(parent)) {
                self.evictable
                    .insert((self.cached[parent].as_ref().unwrap().used, parent));
            }
        }
        self.free.push_back(block);
    }

    pub(crate) fn clear_cache(&mut self) {
        while !self.evictable.is_empty() {
            self.evict();
        }
    }

    pub fn free(&mut self, id: RequestId) -> Result<Vec<BlockId>, AllocatorError> {
        let entry = self
            .allocations
            .remove(&id)
            .ok_or_else(|| self.missing(id))?;
        for &block in &entry.blocks {
            self.release(block);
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
        BlockStats {
            blocks_total,
            blocks_in_use: self.owned,
            blocks_free,
            blocks_cached: blocks_total - blocks_free - self.owned,
            shared_references: self.shared,
            live_tokens: self.live_tokens - self.shared * self.block_size,
            allocated_slots: self.owned * self.block_size,
            bytes_per_slot: self.bytes_per_slot,
        }
    }

    pub fn check_invariants(&self) {
        let mut refs = vec![0; self.num_blocks()];
        for (&owner, entry) in &self.allocations {
            assert_eq!(entry.blocks.len(), entry.tokens.div_ceil(self.block_size));
            assert!(!self.freed.contains(&owner));
            for (index, &block) in entry.blocks.iter().enumerate() {
                refs[block] += 1;
                if let Some(node) = &self.cached[block] {
                    let expected = index
                        .checked_sub(1)
                        .map_or(RadixParent::Root(entry.ns), |i| {
                            RadixParent::Block(entry.blocks[i])
                        });
                    assert_eq!(node.parent, expected);
                    assert!((index + 1) * self.block_size <= entry.tokens);
                } else {
                    assert_eq!(refs[block], 1);
                }
            }
        }
        assert_eq!(refs, self.refs);
        let free: HashSet<_> = self.free.iter().copied().collect();
        assert_eq!(free.len(), self.free.len());
        let mut evictable = BTreeSet::new();
        let mut nodes = 0usize;
        for (block, &count) in refs.iter().enumerate() {
            let node = &self.cached[block];
            assert_eq!(free.contains(&block), count == 0 && node.is_none());
            if let Some(node) = node {
                nodes += 1;
                assert_eq!(self.radix[&node.parent][&node.tokens], block);
                if count == 0 && !self.radix.contains_key(&RadixParent::Block(block)) {
                    evictable.insert((node.used, block));
                }
            }
        }
        assert_eq!(nodes, self.radix.values().map(HashMap::len).sum());
        assert_eq!(evictable, self.evictable);
        assert_eq!(self.owned, refs.iter().filter(|&&count| count != 0).count());
        assert_eq!(
            self.shared,
            refs.iter().map(|&count| count.saturating_sub(1)).sum()
        );
        assert_eq!(
            self.live_tokens,
            self.allocations.values().map(|e| e.tokens).sum()
        );
        assert!(self.recent.len() <= RECENT_FREES);
        assert_eq!(self.freed, self.recent.iter().copied().collect());
        assert_eq!(self.freed.len(), self.recent.len());
    }
}

#[cfg(test)]
mod tests {
    use super::BlockAllocator;

    #[test]
    fn evicts_oldest_idle_leaf_and_keeps_pinned_siblings() {
        let mut pool = BlockAllocator::new(4, 2, 1).unwrap();
        for (id, tokens) in [(0, [1, 2, 3, 4]), (1, [1, 2, 5, 6]), (2, [7, 8, 9, 10])] {
            let prefix = pool.prefix(0, &tokens);
            assert!(pool.admit(id, 0, prefix.clone(), tokens.len() - prefix.len() * 2));
            pool.publish(id, &tokens, prefix.len() * 2);
            pool.free(id).unwrap();
        }
        let pinned = pool.prefix(0, &[1, 2, 5, 6]);
        assert_eq!(pinned.len(), 2);
        assert!(pool.admit(3, 0, pinned.clone(), 0));
        pool.allocate(4, 2).unwrap();
        assert_eq!(pool.prefix(0, &[7, 8, 9, 10]).len(), 1);
        assert_eq!(pool.prefix(0, &[1, 2, 5, 6]), pinned);
        assert_eq!(pool.prefix(0, &[1, 2, 3, 4]).len(), 1);
        pool.check_invariants();
    }
}
