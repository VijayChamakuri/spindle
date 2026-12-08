from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import sys
from collections.abc import Mapping
from pathlib import Path
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
import m5_run

MODEL_05 = m5_run.MODEL_05
MODEL_7 = {
    "name": "Qwen/Qwen2.5-7B-Instruct",
    "revision": "a09a35458c702b33eeacc393d103063234e8bc28",
    "dtype": "bfloat16",
}
PINS = {
    "uv": "0.13.12",
    "torch": "2.15.0",
    "triton": "3.9.0",
    "ninja": "1.13.2",
    "flashinfer": "0.7.6.post1",
    "vllm": "0.34.0",
    "llamacpp_tag": "b13065",
    "llamacpp_sha": "5bc3f57a4c96b5dc1e3537404643a969db190c2e",
    "py_spy": "0.4.4",
    "flamegraph": "0.6.15",
}
DEADLINE_MIN = 180
MIN_FREE_GB = 30
HOURLY_USD_VAR = "SPINDLE_GPU_HOURLY_USD"
CONCURRENCIES = (1, 8, 16, 32)


def cuda_arch(raw: str) -> str:
    first = next((line.strip() for line in raw.splitlines() if line.strip()), "")
    arch = first.replace(".", "")
    if not arch.isdigit():
        raise ValueError(f"invalid compute capability: {raw!r}")
    return arch


def parse_hourly_usd(env: Mapping[str, str], *, dry: bool) -> float | None:
    raw = (env.get(HOURLY_USD_VAR) or "").strip()
    if not raw:
        if dry:
            return None
        raise SystemExit(
            f"{HOURLY_USD_VAR} must be set to a positive USD/hr rate for a real GPU run"
        )
    try:
        rate = float(raw)
    except ValueError as err:
        raise SystemExit(f"invalid {HOURLY_USD_VAR}: {raw!r}") from err
    if not math.isfinite(rate) or rate <= 0:
        raise SystemExit(f"invalid {HOURLY_USD_VAR}: must be positive, got {raw!r}")
    return rate


def resolve_checkpoint(stage_data: dict, *, dry: bool) -> str:
    ckpt = stage_data.get("checkpoint")
    if isinstance(ckpt, str) and ckpt:
        return ckpt
    if dry:
        return "CHECKPOINT_7B"
    raise SystemExit("checkpoint-7b stage did not produce a checkpoint path")


class M9Run(m5_run.Run):
    def __init__(self, dry: bool) -> None:
        self.started = monotonic()
        self.deadline = self.started + DEADLINE_MIN * 60
        self.dry = dry
        self.env = dict(os.environ)
        self.env.pop("TRITON_INTERPRET", None)
        self.hourly_usd = parse_hourly_usd(self.env, dry=dry)
        self.scratch = Path("results/tmp/m9-gpu").absolute()
        self.out = Path.cwd() / "results/m9"
        self.archive = Path.home() / "m9-results.tgz"
        self.env.setdefault("CUDA_VISIBLE_DEVICES", "0")
        self.env.setdefault("HF_HOME", str(Path.home() / ".cache/huggingface"))
        self.version = {**m5_run.EMPTY, "host": platform.platform(), "pins": PINS}
        self.stamp = {
            "schema_version": 1,
            "git_sha": m5_run.git("rev-parse", "HEAD"),
            "git_dirty": bool(
                m5_run.git("status", "--porcelain", "--untracked-files=normal")
            ),
            "mode": "dry-run" if dry else "gpu",
        }
        self.entrypoint = "bash scripts/gpu_m9.sh" + (" --dry-run" if dry else "")
        self.model = dict(MODEL_7)
        self.success: dict[str, bool] = {}
        self.python = self.scratch / "venv/bin/python"
        self.vllm_python = self.scratch / "vllm-venv/bin/python"
        self.llama_dir = self.scratch / "llama.cpp"
        self.llama_server = self.llama_dir / "build/bin/llama-server"
        self.llama_venv = self.scratch / "llama-venv/bin/python"
        self.gguf = self.scratch / "qwen2.5-7b.gguf"
        self.cuda_arch = "CUDA_ARCH"
        self.plan_log: list[tuple[str, int, list[str]]] = []
        if not dry:
            self.out.mkdir(parents=True, exist_ok=True)
            (self.out / "profile").mkdir(parents=True, exist_ok=True)
            self.scratch.mkdir(parents=True, exist_ok=True)

    def run_step(
        self,
        name: str,
        command: list[str],
        seconds: int,
        *,
        model: dict | None = None,
        output: bool = False,
        default: dict | None = None,
    ) -> dict:
        self.plan_log.append((name, seconds, command))
        if self.dry:
            self.success[name] = True
            return {"status": "dry-run", **(default or {})}
        return self.step(
            name,
            command,
            model=model or self.model,
            seconds=seconds,
            output=output,
            default=default,
        )

    def _m9(self, stage: str, out_name: str, extra: tuple[str, ...] = ()) -> list[str]:
        return [
            str(self.python),
            "bench/m9.py",
            stage,
            str(self.out / f"{out_name}.json"),
            *extra,
        ]

    def _m5(
        self, stage: str, out_name: str, model: dict, extra: tuple[str, ...] = ()
    ) -> list[str]:
        cmd = [
            str(self.python),
            "bench/m5.py",
            stage,
            str(self.out / f"{out_name}.json"),
            "--model",
            model["name"],
            "--dtype",
            model["dtype"],
        ]
        if model.get("revision"):
            cmd += ["--revision", model["revision"]]
        return cmd + list(extra)

    def _uv_bin(self) -> str:
        return shutil.which("uv") or str(self.scratch / "bin/uv")

    def run_all(self) -> None:
        uv = self._uv_bin()
        deps = str(m5_run.PROJECT / "requirements-gpu.txt")
        pip = [uv, "pip", "install", "--python", str(self.python)]

        self.run_step("system-disk-check", ["df", "-h", "."], 60)
        if not self.dry:
            free_gb = shutil.disk_usage(".").free / (1024**3)
            if free_gb < MIN_FREE_GB:
                raise SystemExit(
                    f"Free disk {free_gb:.1f} GB < {MIN_FREE_GB} GB minimum"
                )
            smi = self.process(
                "gpu-device",
                [
                    "nvidia-smi",
                    "--query-gpu=name,driver_version,memory.total",
                    "--format=csv,noheader",
                ],
                20,
            )
            if smi["status"] == "ok":
                gpu, driver, memory = (
                    (self.scratch / "gpu-device.log")
                    .read_text()
                    .splitlines()[0]
                    .split(", ", 2)
                )
                self.version.update(gpu=gpu, driver=driver, gpu_memory=memory)
            cap = self.process(
                "gpu-compute-cap",
                [
                    "nvidia-smi",
                    "--query-gpu=compute_cap",
                    "--format=csv,noheader",
                ],
                20,
            )
            if cap["status"] != "ok":
                raise SystemExit(f"failed to read GPU compute_cap: {cap.get('error')}")
            self.cuda_arch = cuda_arch(
                (self.scratch / "gpu-compute-cap.log").read_text()
            )
            self.version["cuda_arch"] = self.cuda_arch

        if not self.dry:
            self.env["UV_PROJECT_ENVIRONMENT"] = str(self.python.parent.parent)
            self.env["PATH"] = str(self.python.parent) + os.pathsep + self.env["PATH"]
            if not shutil.which("uv"):
                installer = self.scratch / "uv.sh"
                bin_dir = self.scratch / "bin"
                self.env["UV_UNMANAGED_INSTALL"] = str(bin_dir)
                self.step(
                    "uv-download",
                    [
                        "curl",
                        "-fsSL",
                        f"https://astral.sh/uv/{PINS['uv']}/install.sh",
                        "-o",
                        str(installer),
                    ],
                    seconds=120,
                )
                self.step("uv-install", ["sh", str(installer)], seconds=120)
                uv = str(bin_dir / "uv")
            if not shutil.which("cargo"):
                installer = self.scratch / "rustup.sh"
                self.step(
                    "rustup-download",
                    ["curl", "-fsSL", "https://sh.rustup.rs", "-o", str(installer)],
                    seconds=120,
                )
                self.step(
                    "rustup-install",
                    ["sh", str(installer), "-y", "--profile", "minimal"],
                    seconds=180,
                )
                self.env["PATH"] = (
                    str(Path.home() / ".cargo/bin") + os.pathsep + self.env["PATH"]
                )

        self.run_step(
            "install-spindle-venv",
            [
                uv,
                "sync",
                "--locked",
                "--python",
                "3.12",
                "--no-install-package",
                "torch",
                "--project",
                str(m5_run.PROJECT),
            ],
            600,
        )
        self.run_step("install-cuda-torch", [*pip, "-r", deps], 600)
        self.run_step(
            "install-ninja-flashinfer-pyspy",
            [
                *pip,
                "-c",
                deps,
                f"ninja=={PINS['ninja']}",
                f"flashinfer-python=={PINS['flashinfer']}",
                f"py-spy=={PINS['py_spy']}",
            ],
            360,
        )
        self.run_step(
            "build-gateway",
            ["cargo", "build", "--release", "--locked", "-p", "spindle-server"],
            480,
        )
        self.run_step(
            "install-cargo-flamegraph",
            ["cargo", "install", "--locked", f"flamegraph@{PINS['flamegraph']}"],
            300,
        )
        self.run_step(
            "install-vllm-venv",
            [
                "bash",
                "-c",
                (
                    f"{shlex.quote(uv)} venv --python 3.12 {shlex.quote(str(self.vllm_python.parent.parent))} && "
                    f"{shlex.quote(uv)} pip install --python {shlex.quote(str(self.vllm_python))} vllm=={PINS['vllm']}"
                ),
            ],
            600,
        )
        self.run_step(
            "build-llamacpp",
            [
                "bash",
                "-c",
                (
                    f"rm -rf {shlex.quote(str(self.llama_dir))} && "
                    f"git clone --depth 1 --branch {PINS['llamacpp_tag']} "
                    f"https://github.com/ggml-org/llama.cpp.git {shlex.quote(str(self.llama_dir))} && "
                    f"cmake -S {shlex.quote(str(self.llama_dir))} -B {shlex.quote(str(self.llama_dir / 'build'))} -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES={self.cuda_arch} && "
                    f"cmake --build {shlex.quote(str(self.llama_dir / 'build'))} --target llama-server -j && "
                    f"{shlex.quote(uv)} venv --python 3.12 {shlex.quote(str(self.llama_venv.parent.parent))} && "
                    f"{shlex.quote(uv)} pip install --python {shlex.quote(str(self.llama_venv))} "
                    f"-r {shlex.quote(str(self.llama_dir / 'requirements/requirements-convert_hf_to_gguf.txt'))}"
                ),
            ],
            720,
        )
        versions = self.run_step(
            "versions",
            self._m9(
                "versions",
                "versions",
                (
                    "--vllm-python",
                    str(self.vllm_python),
                    "--llama-server",
                    str(self.llama_server),
                ),
            ),
            60,
            output=True,
        )
        if not self.dry:
            self.version.update(
                {k: versions[k] for k in m5_run.EMPTY if versions.get(k)}
            )
            for k in (
                "vllm_version",
                "llamacpp_version",
                "flashinfer_version",
                "ninja_version",
            ):
                if versions.get(k):
                    self.version[k] = versions[k]

        self.run_step(
            "checkpoint-0.5b",
            self._m5("download-0.5b", "checkpoint-0.5b", MODEL_05),
            600,
            model=MODEL_05,
            output=True,
        )
        dl7 = self.run_step(
            "checkpoint-7b",
            self._m9("download-7b", "checkpoint-7b"),
            900,
            model=MODEL_7,
            output=True,
        )
        ckpt7 = resolve_checkpoint(dl7, dry=self.dry)
        self.run_step(
            "convert-gguf",
            self._m9(
                "convert-gguf",
                "convert-gguf",
                (
                    "--checkpoint",
                    ckpt7,
                    "--llama-dir",
                    str(self.llama_dir),
                    "--llama-python",
                    str(self.llama_venv),
                    "--gguf",
                    str(self.gguf),
                ),
            ),
            480,
            output=True,
        )

        g05 = self.run_step(
            "golden-gpu-0.5b-fp32",
            self._m5("golden-0.5b", "golden-gpu-0.5b-fp32", MODEL_05),
            480,
            model=MODEL_05,
            output=True,
            default={"samples": []},
        )
        # Hard correctness gate: stop before paid comparison runs if 0.5B FP32 golden fails.
        if not self.dry and g05.get("criterion") != "pass":
            raise SystemExit(
                f"0.5B fp32 GPU golden missed: {g05.get('matched_prompts')}/20"
            )

        self.run_step(
            "golden-gpu-7b-bf16",
            self._m5("golden-7b", "golden-gpu-7b-bf16", MODEL_7),
            720,
            model=MODEL_7,
            output=True,
            default={"samples": []},
        )

        # Core 4-engine comparison first, before Spindle-only extras.
        for engine, seconds, extra_args in (
            ("spindle-rust", 900, ()),
            ("vllm", 900, ("--vllm-python", str(self.vllm_python))),
            (
                "llamacpp",
                900,
                ("--llama-server", str(self.llama_server), "--gguf", str(self.gguf)),
            ),
            ("hf-generate", 1200, ()),
        ):
            self.run_step(
                f"compare-{engine}",
                self._m9(
                    "compare-engine",
                    f"compare-{engine}",
                    ("--engine", engine, "--checkpoint", ckpt7, *extra_args),
                ),
                seconds,
                output=True,
            )
        self.run_step(
            "comparison-summary",
            self._m9("summarize-compare", "comparison"),
            60,
            output=True,
        )
        self.run_step(
            "archive-checkpoint",
            [
                "tar",
                "-czf",
                str(self.archive),
                "-C",
                str(self.out.parent.parent),
                "results/m9",
            ],
            60,
        )

        # Spindle-only extras + profiler after core comparison is safely archived.
        self.run_step(
            "extras-kv-prefix-chunk",
            self._m9("extras-kv-prefix-chunk", "extras-kv-prefix-chunk"),
            720,
            output=True,
        )
        self.run_step(
            "extras-speculative",
            self._m9("extras-speculative", "extras-speculative"),
            600,
            output=True,
        )
        self.run_step(
            "kernel-bench-gpu",
            self._m5(
                "kernel-bench",
                "kernel-bench-gpu",
                MODEL_7,
                (
                    "--flashinfer-result",
                    str(self.out / "install-ninja-flashinfer-pyspy.json"),
                ),
            ),
            600,
            output=True,
            default={"cases": []},
        )
        self.run_step(
            "profile-spindle",
            self._m9("profile-spindle", "profile-spindle"),
            480,
            output=True,
        )

    def finish_m9(self) -> None:
        if self.dry:
            total_s = sum(sec for _, sec, _ in self.plan_log)
            rate_str = (
                f"${self.hourly_usd:.2f}/hr"
                if self.hourly_usd is not None
                else f"unset (set {HOURLY_USD_VAR} for a real run)"
            )
            print(
                f"M9 dry-run plan: {len(self.plan_log)} stages, global deadline {DEADLINE_MIN} min, "
                f"nominal stage sum {total_s / 60:.1f} min, disk floor {MIN_FREE_GB} GB, rate {rate_str}"
            )
            print(
                f"7B model: {MODEL_7['name']}@{MODEL_7['revision']} ({MODEL_7['dtype']})"
            )
            print(f"Pins: {json.dumps(PINS, sort_keys=True)}")
            for i, (name, sec, cmd) in enumerate(self.plan_log, 1):
                print(f"{i:2d}. [{sec // 60:2d}m] {name}: {shlex.join(cmd)}")
            return
        assert self.hourly_usd is not None
        for path in self.out.glob("*.json"):
            m5_run.write(path, {**m5_run.read(path), **self.version})
        m5_run.write(
            self.out / "summary.json",
            {
                **self.stamp,
                **self.version,
                "command": self.entrypoint,
                "model": self.model,
                "stages": self.success,
                "deadline_minutes": DEADLINE_MIN,
                "hourly_usd": self.hourly_usd,
                "elapsed_minutes": (monotonic() - self.started) / 60,
                "estimated_cost_usd": ((monotonic() - self.started) / 3600)
                * self.hourly_usd,
            },
        )
        self.env["COPYFILE_DISABLE"] = "1"
        res = self.process(
            "archive",
            [
                "tar",
                "-czf",
                str(self.archive),
                "-C",
                str(self.out.parent.parent),
                "results/m9",
            ],
            120,
            archive=True,
        )
        if res["status"] != "ok":
            raise SystemExit(res["error"])
        digest = hashlib.sha256()
        with self.archive.open("rb") as fh:
            for block in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(block)
        elapsed_min = (monotonic() - self.started) / 60
        cost = (elapsed_min / 60) * self.hourly_usd
        print(f"SHA256: {digest.hexdigest()}  {self.archive}")
        print(f"SCP: scp ubuntu@GPU_HOST:{self.archive} .")
        print(
            f"Elapsed: {elapsed_min:.2f} min  Estimated cost: ${cost:.2f} (@ ${self.hourly_usd:.2f}/hr)"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = M9Run(args.dry_run)
    try:
        run.run_all()
    finally:
        run.finish_m9()


if __name__ == "__main__":
    main()
