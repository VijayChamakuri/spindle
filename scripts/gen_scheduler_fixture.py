"""Write the Rust parity fixture from the standalone Python scheduler."""

import json
from dataclasses import asdict
from pathlib import Path

from spindle_runner.batched_engine import FakeStepRunner
from spindle_runner.kv_blocks import BlockAllocator
from spindle_runner.scheduler import (
    QueueFullError,
    Request,
    RequestTooLargeError,
    Scheduler,
)

FIXTURE = (
    Path(__file__).resolve().parents[1]
    / "crates/spindle-core/tests/fixtures/scheduler.json"
)


def generate() -> dict:
    allocator = BlockAllocator(5, 16)
    phases = []

    class TraceRunner(FakeStepRunner):
        def capture(self, phase, requests, tokens):
            phases.extend(
                {
                    "phase": phase,
                    "id": r.request_id,
                    "blocks": allocator.block_table(r.request_id),
                    "live": allocator.num_tokens(r.request_id),
                    "token": token,
                }
                for r, token in zip(requests, tokens, strict=True)
            )

        def prefill(self, request):
            token = super().prefill(request)
            self.capture("prefill", [request], [token])
            return token

        def decode(self, requests):
            tokens = super().decode(requests)
            self.capture("decode", requests, tokens)
            return tokens

    scheduler = Scheduler(allocator, TraceRunner(), frozenset({0}), 3, 3)
    trace = []

    def submit(rid, prompt_len, last, max_new, stop=None):
        op = {
            "op": "submit",
            "id": rid,
            "prompt_len": prompt_len,
            "last": last,
            "max_new": max_new,
            "stop": stop,
        }
        request = Request(
            rid,
            [1] * (prompt_len - 1) + [last],
            max_new,
            on_token=None if stop is None else lambda token, _: token == stop,
        )
        try:
            scheduler.submit(request)
        except RequestTooLargeError:
            op["error"] = "too_large"
        except QueueFullError:
            op["error"] = "queue_full"
        trace.append(op)

    def cancel(rid):
        trace.append(
            {"op": "cancel", "id": rid, "removed": scheduler.cancel(rid) is not None}
        )

    def step():
        phases.clear()
        finished = scheduler.step()
        trace.append(
            {
                "op": "step",
                "phases": phases[:],
                "finished": [[r.request_id, r.finish_reason] for r in finished],
                "stats": asdict(scheduler.last_stats),
                "waiting": [r.request_id for r in scheduler.waiting],
                "running": [r.request_id for r in scheduler.running],
            }
        )
        allocator.check_invariants()

    submit(1, 16, 50, 5)
    submit(2, 33, 80, 19)
    submit(3, 2, 255, 4)
    submit(4, 1, 0, 1)
    step()  # 3 must wait behind 2 even though its reservation would fit.
    cancel(2)
    submit(5, 80, 0, 1)
    submit(6, 15, 5, 9, stop=8)
    step()  # EOS in prefill. Request 6 crosses a block on its next decode.
    cancel(1)
    cancel(1)
    submit(7, 32, 0, 1)
    submit(8, 15, 254, 4)
    while scheduler.has_work():
        step()
    submit(1, 1, 3, 3)
    cancel(1)
    step()
    return {
        "blocks": 5,
        "block_size": 16,
        "max_batch": 3,
        "max_queue": 3,
        "trace": trace,
    }


if __name__ == "__main__":
    FIXTURE.write_text(json.dumps(generate(), indent=2) + "\n", encoding="utf-8")
