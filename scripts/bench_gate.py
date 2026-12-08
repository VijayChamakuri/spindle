from __future__ import annotations

import argparse
import json
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

DEFAULT_TOLERANCE = 0.10


@dataclass(frozen=True)
class CheckResult:
    metric: str
    direction: str
    baseline: float
    candidate: float | None
    status: str
    detail: str


def _is_checked_metric(name: str, entry: object) -> str | None:
    if not isinstance(entry, dict) or not isinstance(entry.get("value"), int | float):
        return None
    unit = entry.get("unit")
    if "throughput" in name and unit == "tokens/s":
        return "higher"
    if "ttft_p99" in name and unit == "ms":
        return "lower"
    return None


def compare_reports(
    baseline: dict, candidate: dict, tolerance: float = DEFAULT_TOLERANCE
) -> list[CheckResult]:
    base_metrics = baseline.get("metrics") or {}
    cand_metrics = candidate.get("metrics") or {}
    results: list[CheckResult] = []
    for name in sorted(base_metrics):
        direction = _is_checked_metric(name, base_metrics[name])
        if direction is None:
            continue
        base_val = float(base_metrics[name]["value"])
        cand_entry = cand_metrics.get(name)
        cand_val = (
            float(cand_entry["value"])
            if isinstance(cand_entry, dict)
            and isinstance(cand_entry.get("value"), int | float)
            else None
        )
        if cand_val is None:
            results.append(
                CheckResult(
                    name, direction, base_val, None, "MISSING", "missing in candidate"
                )
            )
            continue
        if direction == "higher":
            floor = base_val * (1.0 - tolerance)
            delta = (cand_val - base_val) / base_val if base_val else 0.0
            ok = cand_val >= floor
        else:
            ceiling = base_val * (1.0 + tolerance)
            delta = (cand_val - base_val) / base_val if base_val else 0.0
            ok = cand_val <= ceiling
        results.append(
            CheckResult(
                name,
                direction,
                base_val,
                cand_val,
                "PASS" if ok else "FAIL",
                f"{delta:+.2%} (limit {tolerance:.0%})",
            )
        )
    return results


def gate_pair(
    baseline_path: Path, candidate_path: Path, tolerance: float = DEFAULT_TOLERANCE
) -> tuple[bool, list[CheckResult]]:
    base = json.loads(baseline_path.read_text(encoding="utf-8"))
    if not candidate_path.is_file():
        return False, [
            CheckResult(
                "<file>", "higher", 0.0, None, "MISSING", f"{candidate_path} not found"
            )
        ]
    cand = json.loads(candidate_path.read_text(encoding="utf-8"))
    rows = compare_reports(base, cand, tolerance)
    if not rows:
        return False, [
            CheckResult(
                "<metrics>",
                "higher",
                0.0,
                None,
                "MISSING",
                "no gate metrics in baseline",
            )
        ]
    return all(r.status == "PASS" for r in rows), rows


def gate_tarball(
    baseline_dir: Path,
    tarball: Path,
    tolerance: float = DEFAULT_TOLERANCE,
    subdir: str = "",
) -> tuple[bool, dict[str, list[CheckResult]]]:
    with tempfile.TemporaryDirectory(prefix="spindle-gate-") as tmp:
        root = Path(tmp)
        with tarfile.open(tarball, "r:*") as tar:
            tar.extractall(root, filter="data")
        bdir = baseline_dir / subdir if subdir else baseline_dir
        cdir = (root / "results" / subdir) if subdir else (root / "results")
        return gate_dir(bdir, cdir, tolerance)


def gate_dir(
    baseline_dir: Path, candidate_root: Path, tolerance: float = DEFAULT_TOLERANCE
) -> tuple[bool, dict[str, list[CheckResult]]]:
    files = sorted(baseline_dir.rglob("*.json"))
    if not files:
        return False, {}
    all_ok = True
    report: dict[str, list[CheckResult]] = {}
    for base_file in files:
        rel = base_file.relative_to(baseline_dir)
        ok, rows = gate_pair(base_file, candidate_root / rel, tolerance)
        report[rel.as_posix()] = rows
        all_ok = all_ok and ok
    return all_ok, report


def _print_report(report: dict[str, list[CheckResult]]) -> None:
    for rel, rows in report.items():
        print(f"=== {rel} ===")
        for r in rows:
            cand = "MISSING" if r.candidate is None else f"{r.candidate:.2f}"
            print(
                f"  [{r.status:7s}] {r.metric}: base={r.baseline:.2f} cand={cand} {r.detail}"
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    parser.add_argument("--baseline-dir", type=Path, default=Path("results/baseline"))
    parser.add_argument("--candidate-dir", type=Path, default=Path("results"))
    parser.add_argument("--candidate-tarball", type=Path)
    parser.add_argument("--subdir", default="")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    args = parser.parse_args()

    if args.baseline and args.candidate:
        ok, rows = gate_pair(args.baseline, args.candidate, args.tolerance)
        report = {args.baseline.name: rows}
    elif args.candidate_tarball:
        ok, report = gate_tarball(
            args.baseline_dir, args.candidate_tarball, args.tolerance, args.subdir
        )
    else:
        bdir = args.baseline_dir / args.subdir if args.subdir else args.baseline_dir
        cdir = args.candidate_dir / args.subdir if args.subdir else args.candidate_dir
        ok, report = gate_dir(bdir, cdir, args.tolerance)

    _print_report(report)
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
