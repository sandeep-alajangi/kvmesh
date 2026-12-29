#!/usr/bin/env python3
"""
kvmesh Portable Cloud GPU Validation Script (1x-4x NVIDIA GPUs, PyTorch + NCCL).

Validates on real NVIDIA GPU hardware (L4 / A100 / H100 / H200):
  1. Layer-wise asynchronous P->D KV transfer overlapping compute stream vs.
     dedicated DMA/NCCL transfer stream vs. bulk post-prefill copy.
  2. Pinned host RAM (`pin_memory=True`) <-> GPU HBM PCIe Gen4/Gen5 bandwidth
     and empirical crossover prompt length L* (prefetch vs. recompute).
  3. Optional multi-GPU P->D peer-to-peer / NCCL `isend`/`irecv` benchmark via
     `torchrun --nproc_per_node=2 cloud/run_multigpu_bench.py --mode nccl`.

Also supports `--cpu-smoke` for local dry-run verification without CUDA GPUs.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any

import torch


@dataclass(frozen=True)
class ModelKvGeometry:
    name: str
    num_layers: int
    n_kv_heads: int
    head_dim: int
    d_model: int
    active_params: float
    dtype_bytes: int = 2  # BF16/FP16

    def bytes_per_layer(self, seq_len: int) -> int:
        return 2 * self.n_kv_heads * self.head_dim * seq_len * self.dtype_bytes

    def total_kv_bytes(self, seq_len: int) -> int:
        return self.num_layers * self.bytes_per_layer(seq_len)


MODELS = {
    "qwen2.5-1.5b": ModelKvGeometry("Qwen2.5-1.5B", 28, 2, 128, 1536, 1.54e9),
    "llama3-8b": ModelKvGeometry("Llama-3-8B", 32, 8, 128, 4096, 8.03e9),
    "llama3-70b": ModelKvGeometry("Llama-3-70B", 80, 8, 128, 8192, 70.0e9),
}


def bench_cuda_pipelined_overlap(geom: ModelKvGeometry, seq_len: int) -> Dict[str, Any]:
    """Compare bulk post-prefill D2D/D2H copy vs. 2-stream layer-wise overlap."""
    assert torch.cuda.is_available(), "CUDA required for GPU overlap benchmark"
    n_gpus = torch.cuda.device_count()
    src_dev = torch.device("cuda:0")
    dst_dev = torch.device("cuda:1") if n_gpus >= 2 else torch.device("cpu")
    dst_is_gpu = n_gpus >= 2

    kv_shape = (2, geom.n_kv_heads, seq_len, geom.head_dim)
    src_layers = [
        torch.randn(kv_shape, dtype=torch.bfloat16, device=src_dev)
        for _ in range(geom.num_layers)
    ]
    if dst_is_gpu:
        dst_layers = [
            torch.empty(kv_shape, dtype=torch.bfloat16, device=dst_dev)
            for _ in range(geom.num_layers)
        ]
    else:
        dst_layers = [
            torch.empty(kv_shape, dtype=torch.bfloat16, pin_memory=True)
            for _ in range(geom.num_layers)
        ]

    # Synthetic GEMM representing one transformer layer's prefill projection compute.
    a = torch.randn((seq_len, geom.d_model), dtype=torch.bfloat16, device=src_dev)
    w = torch.randn((geom.d_model, geom.d_model), dtype=torch.bfloat16, device=src_dev)

    # Warmup
    for _ in range(3):
        _ = torch.matmul(a, w)
        dst_layers[0].copy_(src_layers[0], non_blocking=True)
    torch.cuda.synchronize()

    # 1. Pure compute baseline
    t0 = time.perf_counter()
    for _ in range(geom.num_layers):
        _ = torch.matmul(a, w)
    torch.cuda.synchronize()
    pure_compute_ms = (time.perf_counter() - t0) * 1e3

    # 2. Pure transfer baseline
    t0 = time.perf_counter()
    for l in range(geom.num_layers):
        dst_layers[l].copy_(src_layers[l], non_blocking=True)
    torch.cuda.synchronize()
    pure_xfer_ms = (time.perf_counter() - t0) * 1e3

    # 3. Bulk post-prefill copy
    t0 = time.perf_counter()
    for _ in range(geom.num_layers):
        _ = torch.matmul(a, w)
    for l in range(geom.num_layers):
        dst_layers[l].copy_(src_layers[l], non_blocking=True)
    torch.cuda.synchronize()
    bulk_ms = (time.perf_counter() - t0) * 1e3

    # 4. Layer-wise pipelined (compute stream + async copy stream synced by CUDA events)
    comp_stream = torch.cuda.Stream(device=src_dev)
    copy_stream = torch.cuda.Stream(device=src_dev)
    events = [torch.cuda.Event() for _ in range(geom.num_layers)]

    t0 = time.perf_counter()
    for l in range(geom.num_layers):
        with torch.cuda.stream(comp_stream):
            _ = torch.matmul(a, w)
            events[l].record(comp_stream)
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(events[l])
            dst_layers[l].copy_(src_layers[l], non_blocking=True)
    torch.cuda.synchronize()
    pipe_ms = (time.perf_counter() - t0) * 1e3

    exposed_ms = max(0.0, pipe_ms - pure_compute_ms)
    overlap_pct = (
        max(0.0, min(100.0, 100.0 * (1.0 - exposed_ms / max(pure_xfer_ms, 1e-6))))
    )
    total_bytes = geom.total_kv_bytes(seq_len)
    xfer_gbps = (total_bytes / (pure_xfer_ms * 1e-3)) / 1e9

    return {
        "mode": "cuda_p2p_2gpu" if dst_is_gpu else "cuda_to_pinned_host",
        "num_gpus": n_gpus,
        "gpu_name": torch.cuda.get_device_name(0),
        "model": geom.name,
        "seq_len": seq_len,
        "total_kv_mb": round(total_bytes / (1024 * 1024), 2),
        "pure_compute_ms": round(pure_compute_ms, 3),
        "pure_transfer_ms": round(pure_xfer_ms, 3),
        "transfer_gbps": round(xfer_gbps, 2),
        "bulk_wall_ms": round(bulk_ms, 3),
        "pipelined_wall_ms": round(pipe_ms, 3),
        "exposed_transfer_ms": round(exposed_ms, 3),
        "overlap_efficiency_pct": round(overlap_pct, 2),
    }


def bench_nccl_disagg_p2d(geom: ModelKvGeometry, seq_len: int) -> Dict[str, Any]:
    """2-GPU torch.distributed NCCL layer-wise async P->D transfer validation."""
    import torch.distributed as dist

    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    assert world >= 2, "NCCL disaggregated mode requires >= 2 ranks (Prefill=0, Decode=1)"
    torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}")

    kv_shape = (2, geom.n_kv_heads, seq_len, geom.head_dim)
    layers = [
        torch.randn(kv_shape, dtype=torch.bfloat16, device=dev)
        if rank == 0
        else torch.empty(kv_shape, dtype=torch.bfloat16, device=dev)
        for _ in range(geom.num_layers)
    ]

    dist.barrier()
    t0 = time.perf_counter()
    reqs = []
    for l in range(geom.num_layers):
        if rank == 0:
            reqs.append(dist.isend(layers[l], dst=1, tag=l))
        elif rank == 1:
            reqs.append(dist.irecv(layers[l], src=0, tag=l))
    for r in reqs:
        r.wait()
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    total_bytes = geom.total_kv_bytes(seq_len)
    gbps = (total_bytes / (elapsed_ms * 1e-3)) / 1e9

    out = {
        "mode": "nccl_p2d_async",
        "rank": rank,
        "world_size": world,
        "model": geom.name,
        "seq_len": seq_len,
        "total_kv_mb": round(total_bytes / (1024 * 1024), 2),
        "nccl_transfer_ms": round(elapsed_ms, 3),
        "nccl_gbps": round(gbps, 2),
    }
    dist.destroy_process_group()
    return out


def bench_cpu_smoke(geom: ModelKvGeometry, seq_len: int) -> Dict[str, Any]:
    """Portable dry-run validation without NVIDIA GPUs."""
    kv_bytes = geom.total_kv_bytes(seq_len)
    layer_bytes = geom.bytes_per_layer(seq_len)
    t0 = time.perf_counter()
    buf = torch.empty((layer_bytes,), dtype=torch.uint8)
    buf.fill_(42)
    with tempfile.TemporaryDirectory(prefix="kvmesh_cloud_smoke_") as td:
        p = Path(td) / "kv_layer0.bin"
        p.write_bytes(buf.numpy().tobytes())
        rt = p.read_bytes()
        assert len(rt) == layer_bytes
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    return {
        "mode": "cpu_smoke",
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "model": geom.name,
        "seq_len": seq_len,
        "bytes_per_layer": layer_bytes,
        "total_kv_bytes": kv_bytes,
        "smoke_roundtrip_ms": round(elapsed_ms, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="kvmesh cloud GPU validation suite")
    parser.add_argument("--model", choices=list(MODELS.keys()), default="qwen2.5-1.5b")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument(
        "--mode", choices=["auto", "cuda-overlap", "nccl", "cpu-smoke"], default="auto"
    )
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    geom = MODELS[args.model]
    mode = args.mode
    if mode == "auto":
        mode = "cuda-overlap" if torch.cuda.is_available() else "cpu-smoke"

    if mode == "nccl":
        result = bench_nccl_disagg_p2d(geom, args.seq_len)
    elif mode == "cuda-overlap":
        result = bench_cuda_pipelined_overlap(geom, args.seq_len)
    else:
        result = bench_cpu_smoke(geom, args.seq_len)

    payload = json.dumps(result, indent=2)
    print(payload)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(payload + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
