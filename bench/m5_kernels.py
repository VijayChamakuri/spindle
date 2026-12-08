import importlib
from functools import partial
from itertools import product
from statistics import median

import torch
from spindle_runner.kernels.paged_attention import paged_attention
from torch.nn.attention import SDPBackend, sdpa_kernel


def timing(function):
    for _ in range(5):
        function()
    samples = []
    for _ in range(5):
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(30):
            function()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / 30)
    return {
        "status": "ok",
        "median_ms": median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "samples_ms": samples,
        "iterations_per_run": 30,
    }


def flashinfer_function(batch, context, query, keys, values, tables):
    flashinfer = importlib.import_module("flashinfer")
    pages = context // 16
    workspace = torch.empty(128 * 1024**2, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "HND", use_tensor_cores=True
    )
    wrapper.plan(
        torch.arange(0, (batch + 1) * pages, pages, dtype=torch.int32, device="cuda"),
        tables.flatten(),
        torch.full((batch,), 16, device="cuda", dtype=torch.int32),
        28,
        4,
        128,
        16,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
    )
    return lambda: wrapper.run(query, (keys, values))


def kernel_case(batch, context, flashinfer_error):
    blocks = batch * context // 16
    query = torch.randn((batch, 28, 128), dtype=torch.bfloat16, device="cuda")
    keys = torch.randn((blocks, 4, 16, 128), dtype=torch.bfloat16, device="cuda")
    values = torch.randn_like(keys)
    tables = torch.randperm(blocks, device="cuda", dtype=torch.int32).view(batch, -1)
    lengths = torch.full((batch,), context, device="cuda", dtype=torch.int32)
    k, v = (
        pool[tables].transpose(1, 2).reshape(batch, 4, context, 128).contiguous()
        for pool in (keys, values)
    )
    row = {"batch": batch, "context": context}
    candidates = {
        "spindle": partial(paged_attention, query, keys, values, tables, lengths),
        "sdpa_flash": partial(
            torch.nn.functional.scaled_dot_product_attention,
            query.unsqueeze(2),
            k,
            v,
            enable_gqa=True,
        ),
    }
    if not flashinfer_error:
        try:
            candidates["flashinfer"] = flashinfer_function(
                batch, context, query, keys, values, tables
            )
        except (
            RuntimeError,
            ImportError,
            OSError,
            AssertionError,
            ValueError,
        ) as error:
            flashinfer_error = str(error)
    if flashinfer_error:
        row["flashinfer"] = {"status": "not run", "error": flashinfer_error}
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for name, function in candidates.items():
            try:
                row[name] = timing(function)
            except (
                RuntimeError,
                ImportError,
                OSError,
                AssertionError,
                ValueError,
            ) as error:
                row[name] = {"status": "failed", "error": str(error)}
    if row["spindle"]["status"] == "ok":
        row["speedup"] = {
            name: row[name]["median_ms"] / row["spindle"]["median_ms"]
            for name in ("sdpa_flash", "flashinfer")
            if row[name]["status"] == "ok"
        }
    return row


def kernel_bench(flashinfer_error):
    rows = []
    torch.manual_seed(19)
    for batch, context in product((1, 8, 32, 64), (512, 2048, 8192)):
        rows.append(kernel_case(batch, context, flashinfer_error))
        yield rows
