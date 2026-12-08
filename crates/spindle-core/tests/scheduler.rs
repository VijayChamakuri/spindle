use std::collections::HashMap;

use proptest::prelude::*;
use serde_json::Value;
use spindle_core::allocator::{AllocatorError, BlockAllocator};
use spindle_core::scheduler::{Request, Scheduler};

fn request(id: u64, prompt_len: usize, last: u32, max_new_tokens: usize) -> Request {
    let mut prompt = vec![1; prompt_len];
    *prompt.last_mut().unwrap() = last;
    Request {
        id,
        prompt,
        max_new_tokens,
    }
}

fn next(token: u32) -> u32 {
    (token + 1) % 256
}

#[test]
fn matches_python_fixture_tokens() {
    let fixture: Value = serde_json::from_str(include_str!("fixtures/scheduler.json")).unwrap();
    let mut scheduler =
        Scheduler::new(BlockAllocator::new(5, 16, 1).unwrap(), 3, 3, true, 7).unwrap();
    let mut requests = HashMap::new();
    let mut tokens = HashMap::<u64, Vec<u32>>::new();
    for op in fixture["trace"].as_array().unwrap() {
        match op["op"].as_str().unwrap() {
            "submit" if op["error"].is_null() => {
                let id = op["id"].as_u64().unwrap();
                requests.insert(id, op);
                tokens.remove(&id);
            }
            "step" => {
                for entry in op["phases"].as_array().unwrap() {
                    let id = entry["id"].as_u64().unwrap();
                    tokens
                        .entry(id)
                        .or_default()
                        .push(entry["token"].as_u64().unwrap() as u32);
                }
                for pair in op["finished"].as_array().unwrap() {
                    let id = pair[0].as_u64().unwrap();
                    let op = requests[&id];
                    scheduler
                        .submit(request(
                            id,
                            op["prompt_len"].as_u64().unwrap() as usize,
                            op["last"].as_u64().unwrap() as u32,
                            op["max_new"].as_u64().unwrap() as usize,
                        ))
                        .unwrap();
                    let stop = op["stop"].as_u64().map(|token| token as u32);
                    let mut actual = Vec::new();
                    for _ in 0..100 {
                        let (decode, extend) = scheduler.plan();
                        for (id, token) in generated(decode, extend) {
                            actual.push(token);
                            scheduler.accept(id, token, token == 0 || Some(token) == stop);
                        }
                        scheduler.finish_step();
                        if !scheduler.has_work() {
                            break;
                        }
                    }
                    assert_eq!(actual, tokens.remove(&id).unwrap());
                }
            }
            _ => {}
        }
    }
}

fn generated(
    decode: Vec<spindle_core::scheduler::Decode>,
    extend: Vec<spindle_core::scheduler::Extend>,
) -> impl Iterator<Item = (u64, u32)> {
    decode
        .into_iter()
        .map(|entry| (entry.id, next(entry.token)))
        .chain(
            extend
                .into_iter()
                .filter(|entry| entry.sample)
                .map(|entry| (entry.id, next(*entry.tokens.last().unwrap()))),
        )
}

#[test]
fn shares_live_prefix_and_evicts_only_idle_leaves_in_lru_order() {
    let mut s = Scheduler::new(BlockAllocator::new(6, 2, 1).unwrap(), 2, 4, true, 8).unwrap();
    for (id, prompt) in [(0, vec![1, 2, 3]), (1, vec![4, 5, 6]), (2, vec![1, 2, 7])] {
        s.submit(Request {
            id,
            prompt,
            max_new_tokens: 1,
        })
        .unwrap();
        let (decode, extend) = s.plan();
        assert_eq!(extend[0].position, if id == 2 { 2 } else { 0 });
        for (id, token) in generated(decode, extend) {
            s.accept(id, token, false);
        }
        s.finish_step();
    }
    s.submit(Request {
        id: 3,
        prompt: vec![1, 2, 7],
        max_new_tokens: 2,
    })
    .unwrap();
    s.submit(Request {
        id: 4,
        prompt: vec![1, 2, 8, 9, 10, 11, 12, 13, 14],
        max_new_tokens: 1,
    })
    .unwrap();
    let (decode, extend) = s.plan();
    assert_eq!(extend.len(), 2);
    assert_eq!(extend[0].blocks[0], extend[1].blocks[0]);
    assert_eq!(s.allocator().stats().shared_references, 1);
    assert_eq!(s.allocator().stats().blocks_cached, 0);
    for (id, token) in generated(decode, extend) {
        s.accept(id, token, false);
    }
    s.finish_step();
    s.check_invariants();
    assert!(s.cancel(3));
    assert!(!s.cancel(4));
    assert_eq!(s.allocator().stats().shared_references, 0);
    s.check_invariants();

    s.submit(Request {
        id: 5,
        prompt: vec![4, 5, 6],
        max_new_tokens: 1,
    })
    .unwrap();
    assert_eq!(s.plan().1[0].position, 0);
}

#[test]
fn newest_is_preempted_and_recomputes_without_a_duplicate_token() {
    fn run(blocks: usize) -> (HashMap<u64, Vec<u32>>, u64) {
        let mut s =
            Scheduler::new(BlockAllocator::new(blocks, 2, 1).unwrap(), 2, 2, true, 4).unwrap();
        s.submit(request(0, 2, 40, 4)).unwrap();
        s.submit(request(1, 2, 70, 4)).unwrap();
        let mut out = HashMap::<u64, Vec<u32>>::new();
        for _ in 0..30 {
            let before = s.counters().preemptions;
            let (decode, extend) = s.plan();
            if s.counters().preemptions > before {
                assert_eq!(s.waiting_ids().next(), Some(1));
            }
            for (id, token) in generated(decode, extend) {
                out.entry(id).or_default().push(token);
                s.accept(id, token, false);
            }
            s.finish_step();
            s.check_invariants();
            if !s.has_work() {
                break;
            }
        }
        assert!(!s.has_work());
        assert_eq!(s.counters().admissions, 2);
        assert_eq!(s.counters().prompt_tokens, 4);
        assert_eq!(s.counters().cached_prompt_tokens, 0);
        (out, s.counters().preemptions)
    }
    let (pressured, preemptions) = run(3);
    assert!(preemptions > 0);
    assert_eq!(pressured, run(12).0);
}

#[test]
fn handles_slots_exhaustion_and_recent_free_eviction() {
    let mut pool = BlockAllocator::new(2, 16, 32).unwrap();
    assert_eq!(pool.allocate(0, 18).unwrap(), &[0, 1]);
    assert_eq!(
        pool.slots(0, 15, 3).unwrap(),
        (vec![0, 1, 1], vec![15, 0, 1])
    );
    assert_eq!(pool.allocate(0, 1), Err(AllocatorError::Duplicate(0)));
    assert_eq!(
        pool.append_tokens(0, 15),
        Err(AllocatorError::OutOfBlocks(0))
    );
    assert_eq!(pool.num_tokens(0), Ok(18));
    assert_eq!(pool.stats().live_bytes(), 18 * 32);
    assert_eq!(pool.free(0), Ok(vec![0, 1]));
    assert_eq!(pool.free(0), Err(AllocatorError::DoubleFree(0)));
    for id in 1..=1024 {
        pool.allocate(id, 0).unwrap();
        assert_eq!(pool.free(id), Ok(vec![]));
    }
    assert_eq!(pool.free(0), Err(AllocatorError::Unknown(0)));
    assert_eq!(pool.free(1), Err(AllocatorError::DoubleFree(1)));
    assert_eq!(pool.allocate(1, 1).unwrap(), &[0]);
    pool.check_invariants();
}

fn assert_pool(scheduler: &Scheduler) {
    scheduler.check_invariants();
    let stats = scheduler.allocator().stats();
    assert_eq!(
        stats.blocks_free + stats.blocks_cached + stats.blocks_in_use,
        stats.blocks_total
    );
    assert_eq!(
        stats.kv_waste(),
        if stats.allocated_bytes() == 0 {
            0.0
        } else {
            (stats.allocated_bytes() - stats.live_bytes()) as f64 / stats.allocated_bytes() as f64
        }
    );
}

fn step(scheduler: &mut Scheduler, limits: &mut HashMap<u64, (usize, usize)>) {
    let (decode, extend) = scheduler.plan();
    for (id, token) in generated(decode, extend) {
        scheduler.accept(id, token, token == 0);
    }
    assert_pool(scheduler);
    let reserved: usize = scheduler
        .running_ids()
        .map(|id| {
            let (prompt, max_new) = limits[&id];
            prompt + max_new - 1
        })
        .sum();
    let logical = scheduler.allocator().stats();
    let live = logical.live_tokens + logical.shared_references * scheduler.allocator().block_size();
    let stats = scheduler.finish_step();
    assert!(stats.live_tokens <= logical.live_tokens);
    assert_eq!(
        stats.contiguous_waste,
        if reserved == 0 {
            0.0
        } else {
            (reserved - live) as f64 / reserved as f64
        }
    );
    limits.retain(|id, _| {
        scheduler
            .running_ids()
            .chain(scheduler.waiting_ids())
            .any(|r| r == *id)
    });
}

proptest! {
    #![proptest_config(ProptestConfig {
        cases: 256,
        ..ProptestConfig::default()
    })]

    #[test]
    fn mixed_lifecycles(ops in prop::collection::vec((0u8..4, 0u64..22, 1usize..50, 1usize..67, any::<u8>()), 1..180)) {
        let mut scheduler = Scheduler::new(BlockAllocator::new(16, 16, 24).unwrap(), 7, 8, true, 29).unwrap();
        let mut raw = BlockAllocator::new(5, 16, 24).unwrap();
        let mut limits = HashMap::new();
        for (op, id, prompt, max_new, last) in ops {
            match op {
                0 => {
                    if scheduler.submit(request(id, prompt, last.into(), max_new)).is_ok() {
                        limits.insert(id, (prompt, max_new));
                    }
                    let _ = raw.allocate(id, prompt);
                }
                1 => {
                    assert_eq!(scheduler.cancel(id), limits.remove(&id).is_some());
                    assert!(!scheduler.cancel(id));
                    let _ = raw.append_tokens(id, max_new);
                }
                2 => step(&mut scheduler, &mut limits),
                _ => {
                    if raw.free(id).is_ok() {
                        assert_eq!(raw.free(id), Err(AllocatorError::DoubleFree(id)));
                    }
                }
            }
            assert_pool(&scheduler);
            raw.check_invariants();
            let stats = raw.stats();
            assert_eq!(stats.blocks_free + stats.blocks_cached + stats.blocks_in_use, stats.blocks_total);
        }
        for _ in 0..(22 * 67) {
            if !scheduler.has_work() {
                break;
            }
            step(&mut scheduler, &mut limits);
        }
        assert!(!scheduler.has_work());
        assert!(limits.is_empty());
        assert_eq!(scheduler.allocator().stats().blocks_in_use, 0);
        for id in 0..22 {
            let _ = raw.free(id);
        }
        assert_eq!(raw.stats().blocks_in_use, 0);
        raw.check_invariants();
    }

    #[test]
    fn speculative_variable_advance_block_accounting(
        ops in prop::collection::vec((0u8..4, 0u64..18, 1usize..40, 1usize..48, any::<u8>()), 1..160),
        accept_rolls in prop::collection::vec(0usize..16, 1..64),
    ) {
        let mut scheduler = Scheduler::new(BlockAllocator::new(14, 16, 24).unwrap(), 6, 8, true, 32)
            .unwrap()
            .with_speculative(4);
        let mut limits = HashMap::<u64, (usize, usize)>::new();
        let mut outputs = HashMap::<u64, Vec<u32>>::new();
        let mut expected = HashMap::<u64, Vec<u32>>::new();
        let mut roll_idx = 0usize;

        let mut run_step = |scheduler: &mut Scheduler,
                            limits: &mut HashMap<u64, (usize, usize)>,
                            outputs: &mut HashMap<u64, Vec<u32>>| {
            let (decode, extend) = scheduler.plan();
            for entry in decode {
                let max_advance = 1 + entry.max_draft;
                let count = 1 + (accept_rolls[roll_idx % accept_rolls.len()] % max_advance);
                roll_idx += 1;
                let mut batch = Vec::with_capacity(count);
                let mut cur = entry.token;
                let mut stop = false;
                for _ in 0..count {
                    cur = next(cur);
                    batch.push(cur);
                    if cur == 0 {
                        stop = true;
                        break;
                    }
                }
                outputs.entry(entry.id).or_default().extend_from_slice(&batch);
                scheduler.accept_many(entry.id, &batch, stop);
            }
            for entry in extend {
                if entry.sample {
                    let token = next(*entry.tokens.last().unwrap());
                    outputs.entry(entry.id).or_default().push(token);
                    scheduler.accept(entry.id, token, token == 0);
                }
            }
            assert_pool(scheduler);
            scheduler.finish_step();
            assert_pool(scheduler);
            limits.retain(|id, _| {
                scheduler
                    .running_ids()
                    .chain(scheduler.waiting_ids())
                    .any(|r| r == *id)
            });
        };

        for (op, id, prompt, max_new, last) in ops {
            match op {
                0 => {
                    if scheduler.submit(request(id, prompt, last.into(), max_new)).is_ok() {
                        limits.insert(id, (prompt, max_new));
                        outputs.insert(id, Vec::new());
                        let mut exp = Vec::new();
                        let mut cur = u32::from(last);
                        for _ in 0..max_new {
                            cur = next(cur);
                            exp.push(cur);
                            if cur == 0 {
                                break;
                            }
                        }
                        expected.insert(id, exp);
                    }
                }
                1 => {
                    let removed = limits.remove(&id).is_some();
                    assert_eq!(scheduler.cancel(id), removed);
                    if removed {
                        outputs.remove(&id);
                        expected.remove(&id);
                    }
                }
                _ => run_step(&mut scheduler, &mut limits, &mut outputs),
            }
            assert_pool(&scheduler);
        }
        for _ in 0..(18 * 48) {
            if !scheduler.has_work() {
                break;
            }
            run_step(&mut scheduler, &mut limits, &mut outputs);
        }
        assert!(!scheduler.has_work());
        assert!(limits.is_empty());
        assert_eq!(scheduler.allocator().stats().blocks_in_use, 0);
        for (id, exp) in expected {
            assert_eq!(outputs[&id], exp);
        }
    }
}

#[test]
fn prefix_cache_isolates_adapter_namespaces() {
    let pool = BlockAllocator::new(32, 4, 1).unwrap();
    let mut s = Scheduler::new(pool, 4, 8, true, 512).unwrap();
    let prompt = vec![1, 2, 3, 4, 5, 6, 7, 8, 9];
    s.submit_namespaced(
        Request {
            id: 1,
            prompt: prompt.clone(),
            max_new_tokens: 1,
        },
        0,
    )
    .unwrap();
    let (_, ext) = s.plan();
    assert_eq!(ext[0].position, 0);
    s.accept(1, 10, true);
    s.finish_step();

    s.submit_namespaced(
        Request {
            id: 2,
            prompt: prompt.clone(),
            max_new_tokens: 1,
        },
        1,
    )
    .unwrap();
    let (_, ext) = s.plan();
    assert_eq!(ext[0].position, 0);
    s.accept(2, 11, true);
    s.finish_step();

    s.submit_namespaced(
        Request {
            id: 3,
            prompt,
            max_new_tokens: 1,
        },
        1,
    )
    .unwrap();
    let (_, ext) = s.plan();
    assert_eq!(ext[0].position, 8);
    s.accept(3, 12, true);
    s.finish_step();
    s.check_invariants();
}
