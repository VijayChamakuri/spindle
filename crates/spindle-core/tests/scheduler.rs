use std::collections::HashMap;

use proptest::prelude::*;
use serde::Deserialize;
use serde_json::{json, Value};
use spindle_core::allocator::{AllocatorError, BlockAllocator};
use spindle_core::scheduler::{Request, Scheduler, SchedulerError, StepStats};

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

#[derive(Deserialize)]
struct Fixture {
    blocks: usize,
    block_size: usize,
    max_batch: usize,
    max_queue: usize,
    trace: Vec<Value>,
}

#[test]
fn replays_python_scheduler_trace() {
    let fixture: Fixture = serde_json::from_str(include_str!("fixtures/scheduler.json")).unwrap();
    let allocator = BlockAllocator::new(fixture.blocks, fixture.block_size, 1).unwrap();
    let mut scheduler = Scheduler::new(allocator, fixture.max_batch, fixture.max_queue).unwrap();
    let mut stops = HashMap::new();
    for (index, op) in fixture.trace.iter().enumerate() {
        match op["op"].as_str().unwrap() {
            "submit" => {
                let id = op["id"].as_u64().unwrap();
                let prompt_len = op["prompt_len"].as_u64().unwrap() as usize;
                let last = op["last"].as_u64().unwrap() as u32;
                let max_new = op["max_new"].as_u64().unwrap() as usize;
                let actual = match scheduler.submit(request(id, prompt_len, last, max_new)) {
                    Ok(()) => {
                        stops.insert(id, op["stop"].as_u64().map(|token| token as u32));
                        None
                    }
                    Err(SchedulerError::RequestTooLarge { .. }) => Some("too_large"),
                    Err(SchedulerError::QueueFull(_)) => Some("queue_full"),
                    Err(other) => panic!("unexpected submission error {other}"),
                };
                assert_eq!(actual, op["error"].as_str(), "operation {index}");
            }
            "cancel" => {
                let id = op["id"].as_u64().unwrap();
                assert_eq!(scheduler.cancel(id), op["removed"], "operation {index}");
                stops.remove(&id);
            }
            "step" => {
                let mut phases = Vec::new();
                let mut finished = Vec::new();
                let mut accept = |scheduler: &mut Scheduler, phase, id, blocks, live, token| {
                    phases.push(json!({
                        "phase": phase, "id": id, "blocks": blocks, "live": live, "token": token
                    }));
                    if let Some(reason) =
                        scheduler.accept(id, token, token == 0 || stops[&id] == Some(token))
                    {
                        finished.push(json!([id, reason]));
                        stops.remove(&id);
                    }
                };
                for entry in scheduler.prefill() {
                    let token = next(*entry.prompt.last().unwrap());
                    accept(
                        &mut scheduler,
                        "prefill",
                        entry.id,
                        entry.blocks,
                        entry.prompt.len(),
                        token,
                    );
                }
                for entry in scheduler.decode() {
                    let token = next(entry.token);
                    accept(
                        &mut scheduler,
                        "decode",
                        entry.id,
                        entry.blocks,
                        entry.position + 1,
                        token,
                    );
                }
                let stats = scheduler.finish_step();
                let expected: StepStats = serde_json::from_value(op["stats"].clone()).unwrap();
                assert_eq!(stats, expected, "operation {index}");
                assert_eq!(json!(phases), op["phases"], "operation {index}");
                assert_eq!(json!(finished), op["finished"], "operation {index}");
                assert_eq!(
                    json!(scheduler.waiting_ids().collect::<Vec<_>>()),
                    op["waiting"]
                );
                assert_eq!(
                    json!(scheduler.running_ids().collect::<Vec<_>>()),
                    op["running"]
                );
            }
            other => panic!("unknown operation {other}"),
        }
        scheduler.check_invariants();
    }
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
    assert_eq!(stats.blocks_free + stats.blocks_in_use, stats.blocks_total);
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
    for entry in scheduler.prefill() {
        let token = next(*entry.prompt.last().unwrap());
        scheduler.accept(entry.id, token, token == 0);
    }
    for entry in scheduler.decode() {
        let token = next(entry.token);
        scheduler.accept(entry.id, token, token == 0);
    }
    assert_pool(scheduler);
    let reserved: usize = scheduler
        .running_ids()
        .map(|id| {
            let (prompt, max_new) = limits[&id];
            prompt + max_new - 1
        })
        .sum();
    let stats = scheduler.finish_step();
    assert_eq!(
        stats.contiguous_waste,
        if reserved == 0 {
            0.0
        } else {
            (reserved - stats.live_tokens) as f64 / reserved as f64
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
        let mut scheduler = Scheduler::new(BlockAllocator::new(16, 16, 24).unwrap(), 7, 8).unwrap();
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
            assert_eq!(stats.blocks_free + stats.blocks_in_use, stats.blocks_total);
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
}
