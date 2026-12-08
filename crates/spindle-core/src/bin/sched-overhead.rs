//! Time scheduler plus allocator steps with deterministic scalar fake-model output.

use std::error::Error;
use std::fs;
use std::hint::black_box;
use std::process::Command;
use std::time::Instant;

use serde_json::{json, Map, Value};
use spindle_core::allocator::BlockAllocator;
use spindle_core::scheduler::{Request, Scheduler};

const LEVELS: [usize; 4] = [1, 4, 8, 16];
const RUNS: usize = 5;
const GROUPS: usize = 12;
const PROMPT: usize = 16;
const NEW_TOKENS: usize = 64;

fn group(scheduler: &mut Scheduler, ids: &mut u64, batch: usize, samples: &mut Vec<u64>) {
    for _ in 0..batch {
        scheduler
            .submit(Request {
                id: *ids,
                prompt: vec![1; PROMPT],
                max_new_tokens: NEW_TOKENS,
            })
            .expect("fixed batch fits");
        *ids += 1;
    }
    while scheduler.has_work() {
        let started = Instant::now();
        let (decode, extend) = scheduler.plan();
        for entry in decode {
            let token = (entry.token + 1) % 256;
            scheduler.accept(entry.id, token, false);
        }
        for entry in extend.into_iter().filter(|entry| entry.sample) {
            let token = (entry.tokens.last().expect("fixed prompt") + 1) % 256;
            scheduler.accept(entry.id, token, false);
        }
        black_box(scheduler.finish_step());
        samples.push(started.elapsed().as_nanos() as u64);
    }
}

fn percentile(ordered: &[u64], p: f64) -> f64 {
    let i = p * (ordered.len() - 1) as f64;
    let lo = ordered[i.floor() as usize] as f64;
    let hi = ordered[i.ceil() as usize] as f64;
    lo + (hi - lo) * i.fract()
}

fn spread(values: &[f64]) -> Value {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let median = (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.0;
    json!({
        "value": median, "unit": "ns/step", "samples": values,
        "spread": {"min": sorted[0], "median": median, "max": sorted[sorted.len() - 1]}
    })
}

fn run(program: &str, args: &[&str]) -> Result<String, Box<dyn Error>> {
    let output = Command::new(program).args(args).output()?;
    if !output.status.success() {
        return Err(format!("{program} failed").into());
    }
    Ok(String::from_utf8(output.stdout)?.trim().into())
}

fn main() -> Result<(), Box<dyn Error>> {
    if !cfg!(all(target_os = "macos", not(debug_assertions))) {
        return Err("run the Mac scheduler overhead benchmark in release mode".into());
    }
    let git_sha = run("git", &["rev-parse", "HEAD"])?;
    if !run("git", &["status", "--porcelain"])?.is_empty() {
        return Err("commit the tree before running measurements".into());
    }
    let started_at = run("date", &["-u", "+%Y-%m-%dT%H:%M:%SZ"])?;
    let mut metrics = Map::new();
    let mut raw = Map::new();
    for batch in LEVELS {
        let mut scheduler = Scheduler::new(BlockAllocator::default(), batch, 64, false, 0)?;
        let mut ids = 0;
        group(&mut scheduler, &mut ids, batch, &mut Vec::new());
        let mut measured = Vec::new();
        let mut medians = Vec::new();
        let mut p99s = Vec::new();
        for _ in 0..RUNS {
            let swap = run("sysctl", &["-n", "vm.swapusage"])?;
            let mut steps = Vec::with_capacity(GROUPS * NEW_TOKENS);
            for _ in 0..GROUPS {
                group(&mut scheduler, &mut ids, batch, &mut steps);
            }
            let mut sorted = steps.clone();
            sorted.sort_unstable();
            medians.push(percentile(&sorted, 0.5));
            p99s.push(percentile(&sorted, 0.99));
            assert_eq!(scheduler.allocator().stats().blocks_in_use, 0);
            measured.push(json!({"swap_before": swap, "step_ns": steps}));
        }
        println!(
            "Rust batch {batch}: {RUNS} runs, {} steps per run",
            GROUPS * NEW_TOKENS
        );
        metrics.insert(format!("step_p50_b{batch}"), spread(&medians));
        metrics.insert(format!("step_p99_b{batch}"), spread(&p99s));
        raw.insert(batch.to_string(), json!(measured));
    }
    let path = "results/tmp/sched-overhead-mac-cpu-rust.json";
    let result = json!({
        "schema_version": 1, "benchmark": "scheduler_overhead", "engine": "spindle-rust",
        "command": "cargo run --release --locked -p spindle-core --bin sched-overhead",
        "started_at": started_at, "git_sha": git_sha, "git_dirty": false,
        "hardware": {
            "kind": "mac", "gpu": null, "driver": null, "cpu": run("sysctl", &["-n", "machdep.cpu.brand_string"])?,
            "model": run("sysctl", &["-n", "hw.model"])?,
            "os": format!("macOS {} ({})", run("sw_vers", &["-productVersion"])?, std::env::consts::ARCH),
            "memory_gb": run("sysctl", &["-n", "hw.memsize"])?.parse::<f64>()? / (1u64 << 30) as f64
        },
        "software": {"rust": run("rustc", &["--version"])?, "engines": {"spindle_core": spindle_core::version()}},
        "model": {"name": "spindle-fake", "revision": null, "dtype": "integer token ids", "license": "MIT"},
        "trace": "deterministic synthetic groups",
        "concurrency": LEVELS, "warmup_requests": LEVELS, "runs": RUNS,
        "settings": {"prompt_tokens": PROMPT, "max_new_tokens": NEW_TOKENS, "groups_per_run": GROUPS},
        "metrics": metrics, "raw_samples_path": path, "raw": raw
    });
    fs::create_dir_all("results/tmp")?;
    fs::write(path, serde_json::to_string(&result)? + "\n")?;
    println!("wrote {path}");
    Ok(())
}
