from __future__ import annotations

import json
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_gate  # noqa: E402


def _report(tp: float = 100.0, ttft_p99: float = 500.0, include_ttft: bool = True) -> dict:
    metrics = {
        "0_adapters_throughput_c8": {"value": tp, "unit": "tokens/s"},
        "ignored_ratio": {"value": 0.5, "unit": "ratio"},
    }
    if include_ttft:
        metrics["0_adapters_ttft_p99_c8"] = {"value": ttft_p99, "unit": "ms"}
    return {"metrics": metrics}


def test_gate_passes_within_tolerance(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    cand = tmp_path / "cand.json"
    base.write_text(json.dumps(_report(100.0, 500.0)), encoding="utf-8")
    cand.write_text(json.dumps(_report(92.0, 540.0)), encoding="utf-8")
    ok, rows = bench_gate.gate_pair(base, cand, tolerance=0.10)
    assert ok
    assert all(r.status == "PASS" for r in rows)


def test_gate_fails_on_throughput_drop(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    cand = tmp_path / "cand.json"
    base.write_text(json.dumps(_report(100.0, 500.0)), encoding="utf-8")
    cand.write_text(json.dumps(_report(85.0, 500.0)), encoding="utf-8")
    ok, rows = bench_gate.gate_pair(base, cand, tolerance=0.10)
    assert not ok
    by_name = {r.metric: r.status for r in rows}
    assert by_name["0_adapters_throughput_c8"] == "FAIL"
    assert by_name["0_adapters_ttft_p99_c8"] == "PASS"


def test_gate_fails_on_ttft_p99_rise(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    cand = tmp_path / "cand.json"
    base.write_text(json.dumps(_report(100.0, 500.0)), encoding="utf-8")
    cand.write_text(json.dumps(_report(100.0, 560.0)), encoding="utf-8")
    ok, rows = bench_gate.gate_pair(base, cand, tolerance=0.10)
    assert not ok
    by_name = {r.metric: r.status for r in rows}
    assert by_name["0_adapters_ttft_p99_c8"] == "FAIL"


def test_gate_fails_on_missing_metric(tmp_path: Path) -> None:
    base = tmp_path / "base.json"
    cand = tmp_path / "cand.json"
    base.write_text(json.dumps(_report(100.0, 500.0, True)), encoding="utf-8")
    cand.write_text(json.dumps(_report(100.0, 500.0, False)), encoding="utf-8")
    ok, rows = bench_gate.gate_pair(base, cand, tolerance=0.10)
    assert not ok
    by_name = {r.metric: r.status for r in rows}
    assert by_name["0_adapters_ttft_p99_c8"] == "MISSING"


def test_gate_tarball_mode(tmp_path: Path) -> None:
    bdir = tmp_path / "baseline"
    (bdir / "m8").mkdir(parents=True)
    (bdir / "m8/lora.json").write_text(json.dumps(_report(100.0, 500.0)), encoding="utf-8")
    cand_root = tmp_path / "pkg/results/m8"
    cand_root.mkdir(parents=True)
    (cand_root / "lora.json").write_text(json.dumps(_report(95.0, 520.0)), encoding="utf-8")
    tgz = tmp_path / "out.tgz"
    with tarfile.open(tgz, "w:gz") as tar:
        tar.add(tmp_path / "pkg/results", arcname="results")
    ok, report = bench_gate.gate_tarball(bdir, tgz, tolerance=0.10)
    assert ok and "m8/lora.json" in report
