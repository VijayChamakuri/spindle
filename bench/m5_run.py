import argparse
import hashlib
import json
import os
import platform
import shlex
import shutil
import signal
import subprocess
import tempfile
from pathlib import Path
from time import monotonic

PROJECT = Path("python/spindle_runner")
PIN = "7ae557604adf67be50417f59c2c2f167def9a775"
MODEL_05 = {"name": "Qwen/Qwen2.5-0.5B-Instruct", "revision": PIN, "dtype": "float32"}
MODEL_7 = {"name": "Qwen/Qwen2.5-7B-Instruct", "revision": None, "dtype": "bfloat16"}
FAKE = {"name": "spindle-fake", "revision": None, "dtype": "fake"}
EMPTY = dict.fromkeys(("gpu", "driver", "cuda", "torch", "triton"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def write(path, data):
    temporary = path.with_name("." + path.name)
    temporary.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def git(*args):
    return subprocess.check_output(["git", *args], text=True, timeout=5).strip()


class Run:
    def __init__(self, dry):
        self.started = monotonic()
        self.deadline = self.started + 120 * 60
        self.dry = dry
        tmp = Path("results/tmp").absolute()
        tmp.mkdir(parents=True, exist_ok=True)
        self.scratch = (
            Path(tempfile.mkdtemp(prefix="m5-dry-run-", dir=tmp))
            if dry
            else tmp / "m5-gpu"
        )
        self.out = (self.scratch if dry else Path.cwd()) / "results/m5"
        self.out.mkdir(parents=True, exist_ok=False)
        self.scratch.mkdir(parents=True, exist_ok=True)
        self.archive = (
            self.scratch / "m5-dry-run.tgz" if dry else Path.home() / "m5-results.tgz"
        )
        self.env = dict(os.environ)
        self.env.pop("TRITON_INTERPRET", None)
        if not dry:
            self.env.setdefault("CUDA_VISIBLE_DEVICES", "0")
            self.env.setdefault("HF_HOME", str(Path.home() / ".cache/huggingface"))
        self.version = {**EMPTY, "host": platform.platform()}
        self.stamp = {
            "schema_version": 1,
            "git_sha": git("rev-parse", "HEAD"),
            "git_dirty": bool(git("status", "--porcelain", "--untracked-files=normal")),
            "mode": "dry-run" if dry else "gpu",
        }
        self.entrypoint = "bash scripts/gpu_m5.sh" + (" --dry-run" if dry else "")
        self.model = dict(FAKE if dry else MODEL_05)
        self.success = {}
        self.python = (
            PROJECT / ".venv/bin/python" if dry else self.scratch / "venv/bin/python"
        )

    def record(self, filename, command, data, model=None):
        write(
            self.out / (filename + ".json"),
            {
                **self.stamp,
                **self.version,
                "command": self.entrypoint,
                "stage_command": shlex.join(command),
                "model": model or self.model,
                **data,
            },
        )

    def process(self, name, command, seconds, archive=False):
        remaining = self.deadline - monotonic() - (5 if archive else 180)
        if remaining < 1:
            return {"status": "not run", "error": "Global deadline reached."}
        log = self.scratch / (name + ".log")
        try:
            with log.open("w") as sink:
                process = subprocess.Popen(
                    command,
                    env=self.env,
                    stdout=sink,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = process.wait(timeout=min(seconds, remaining))
                except (subprocess.TimeoutExpired, KeyboardInterrupt) as error:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait(timeout=5)
                    if isinstance(error, KeyboardInterrupt):
                        raise
                    return {
                        "status": "failed",
                        "error": f"Timed out. {log.read_text(errors='replace')[-4000:]}",
                    }
        except OSError as error:
            return {"status": "failed", "error": str(error)}
        if code:
            return {
                "status": "failed",
                "error": f"Exit {code}. {log.read_text(errors='replace')[-4000:]}",
            }
        return {"status": "ok"}

    def step(self, name, command, model=None, seconds=900, output=False, default=None):
        report = self.out / (name + ".json")
        result = self.process(name, command, seconds)
        payload = read(report) if output else {}
        data = {**(default or {}), **payload, **result}
        if result["status"] == "ok":
            data["status"] = payload.get("status", "ok")
        self.record(name, command, data, model=payload.get("model", model))
        self.success[name] = data["status"] == "ok"
        print(f"{name}: {data['status']}", flush=True)
        return data

    def stage(self, name, stage=None, model=None, seconds=900, default=None, extra=()):
        model = model or self.model
        report = self.out / (name + ".json")
        command = [str(self.python), "bench/m5.py", stage or name, str(report)]
        command += ["--model", model["name"], "--dtype", model["dtype"]]
        if model["revision"]:
            command += ["--revision", model["revision"]]
        if self.dry:
            command.append("--dry-run")
        command.extend(extra)
        data = self.step(
            name, command, model=model, seconds=seconds, output=True, default=default
        )
        if name.startswith("latency-"):
            samples = self.out / (name + "-samples.json")
            self.record(
                samples.stem,
                command,
                {"status": data["status"], "levels": {}, **read(samples)},
                model,
            )
        return data

    def setup(self):
        df = self.process("disk", ["df", "-h", "."], 20)
        print((self.scratch / "disk.log").read_text(), end="")
        if not self.dry:
            smi = self.process("nvidia-smi", ["nvidia-smi"], 20)
            log = self.scratch / "nvidia-smi.log"
            if log.exists():
                print(log.read_text(), end="")
            command = [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ]
            info = self.process("gpu-device", command, 20)
            if info["status"] == "ok":
                gpu, driver, memory = (
                    (self.scratch / "gpu-device.log")
                    .read_text()
                    .splitlines()[0]
                    .split(", ", 2)
                )
                self.version.update(gpu=gpu, driver=driver, gpu_memory=memory)
            self.record("gpu-system", command, {"nvidia_smi": smi, "disk": df})
        uv = shutil.which("uv")
        if not uv and not self.dry:
            installer = self.scratch / "uv.sh"
            bin_dir = self.scratch / "bin"
            self.env["UV_UNMANAGED_INSTALL"] = str(bin_dir)
            self.step(
                "uv-download",
                [
                    "curl",
                    "-fsSL",
                    "https://astral.sh/uv/0.13.12/install.sh",
                    "-o",
                    str(installer),
                ],
                seconds=120,
            )
            self.step("uv-install", ["sh", str(installer)], seconds=120)
            uv = str(bin_dir / "uv")
        uv = uv or "uv"
        if self.dry:
            self.step(
                "python-setup",
                [uv, "sync", "--locked", "--project", str(PROJECT)],
                seconds=300,
            )
        else:
            self.env["UV_PROJECT_ENVIRONMENT"] = str(self.python.parent.parent)
            self.step(
                "dependencies",
                [
                    uv,
                    "sync",
                    "--locked",
                    "--python",
                    "3.12",
                    "--no-install-package",
                    "torch",
                    "--project",
                    str(PROJECT),
                ],
                seconds=720,
            )
            deps = str(PROJECT / "requirements-gpu.txt")
            pip = [uv, "pip", "install", "--python", str(self.python)]
            self.step("cuda-dependencies", [*pip, "-r", deps], seconds=900)
            self.step(
                "flashinfer-install",
                [*pip, "-c", deps, "flashinfer-python==0.7.6.post1"],
                seconds=300,
            )
        if not shutil.which("cargo") and not self.dry:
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
        self.step(
            "gateway-build",
            ["cargo", "build", "--release", "--locked", "-p", "spindle-server"],
            seconds=600,
        )
        versions = self.stage("versions", seconds=60)
        self.version.update(
            {key: versions[key] for key in EMPTY if versions.get(key) is not None}
        )

    def benchmarks(self):
        model05, model7 = (FAKE, FAKE) if self.dry else (MODEL_05, MODEL_7)
        checkpoint = None
        if not self.dry:
            qwen = self.stage(
                "checkpoint-0.5b", "download-0.5b", model=MODEL_05, seconds=1200
            )
            model05, checkpoint = qwen["model"], qwen.get("checkpoint")
            model7 = self.stage(
                "checkpoint-7b", "download-7b", model=MODEL_7, seconds=1500
            )["model"]
        self.stage(
            "kernel-correctness-gpu",
            "kernel-correctness",
            model05,
            seconds=900,
            default={"cases": [], "logprob_max_abs": {}},
            extra=("--checkpoint", checkpoint) if checkpoint else (),
        )
        self.stage(
            "kernel-bench-gpu",
            "kernel-bench",
            model7,
            seconds=900,
            default={"cases": []},
            extra=("--flashinfer-result", str(self.out / "flashinfer-install.json")),
        )
        self.stage(
            "golden-gpu-0.5b-fp32",
            "golden-0.5b",
            model05,
            seconds=700,
            default={"samples": []},
        )
        self.stage(
            "golden-gpu-7b-bf16",
            "golden-7b",
            model7,
            seconds=1200,
            default={"samples": []},
        )
        for engine in (
            "spindle-rust",
            "spindle-python",
            "hf-generate",
            "spindle-python-graphs-off",
        ):
            self.stage(
                "latency-gpu-" + engine,
                "latency-" + engine,
                model7,
                seconds=7200,
                default={
                    "engine": engine,
                    "metrics": {},
                    "raw_samples_path": f"results/m5/latency-gpu-{engine}-samples.json",
                },
            )
        self.results(model7)

    def results(self, model):
        def result(name):
            return read(self.out / (name + ".json"))

        rust = result("latency-gpu-spindle-rust").get("metrics", {})
        python = result("latency-gpu-spindle-python").get("metrics", {})
        ratios = {
            str(c): rust[f"throughput_c{c}"]["value"]
            / python[f"throughput_c{c}"]["value"]
            for c in (1, 4, 8, 16, 32)
            if f"throughput_c{c}" in rust and f"throughput_c{c}" in python
        }
        kernel = result("kernel-correctness-gpu")
        logprob = kernel.get("logprob_max_abs", {})
        graph_off = result("latency-gpu-spindle-python-graphs-off").get("metrics", {})
        graph_speedup = {
            str(c): python[f"throughput_c{c}"]["value"]
            / graph_off[f"throughput_c{c}"]["value"]
            for c in (16, 32)
            if f"throughput_c{c}" in python and f"throughput_c{c}" in graph_off
        }
        golden = result("golden-gpu-0.5b-fp32").get("criterion", "not evaluated")
        speed = result("kernel-bench-gpu").get("cases", [])
        checks = {
            "cuda_tolerance": {True: "pass", False: "miss"}.get(
                kernel.get("grid_within_tolerance"), "not evaluated"
            ),
            "fp32_logprob": (
                "not evaluated"
                if "fp32" not in logprob
                else "pass"
                if logprob["fp32"] is not None and logprob["fp32"] <= 1e-4
                else "miss"
            ),
            "golden_0.5b_fp32": golden,
            "rust_at_least_0.95x_python": (
                "not evaluated"
                if len(ratios) != 5
                else "pass"
                if all(value >= 0.95 for value in ratios.values())
                else "miss"
            ),
            "speed_vs_sdpa": "published"
            if any("sdpa_flash" in row.get("speedup", {}) for row in speed)
            else "not run",
            "speed_vs_flashinfer": "published"
            if any("flashinfer" in row.get("speedup", {}) for row in speed)
            else "not run",
        }
        self.record(
            "stop-rule",
            [],
            {
                "checks": checks,
                "throughput_ratios": ratios,
                "graph_speedup": graph_speedup,
                "stages": self.success,
            },
            model,
        )
        print(json.dumps(checks), flush=True)

    def finish(self):
        for path in self.out.glob("*.json"):
            data = read(path)
            write(path, {**data, **self.version})
        self.env["COPYFILE_DISABLE"] = "1"
        result = self.process(
            "archive",
            [
                "tar",
                "-czf",
                str(self.archive),
                "-C",
                str(self.out.parent.parent),
                "results/m5",
            ],
            175,
            archive=True,
        )
        if result["status"] != "ok":
            raise SystemExit(result["error"])
        digest = hashlib.sha256()
        with self.archive.open("rb") as data:
            for block in iter(lambda: data.read(1024 * 1024), b""):
                digest.update(block)
        print(f"{digest.hexdigest()}  {self.archive}")
        print(f"Elapsed minutes {(monotonic() - self.started) / 60:.2f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run = Run(args.dry_run)
    try:
        run.setup()
        run.benchmarks()
    finally:
        run.finish()
    if args.dry_run and not all(
        run.success.get(name, False)
        for name in (
            "python-setup",
            "gateway-build",
            "versions",
            "golden-gpu-0.5b-fp32",
            "golden-gpu-7b-bf16",
            "latency-gpu-spindle-rust",
            "latency-gpu-spindle-python",
            "latency-gpu-hf-generate",
            "latency-gpu-spindle-python-graphs-off",
        )
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
