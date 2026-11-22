# This code was made with the help of Generative AI.
"""
R4: Timing benchmark of the reference CNN
Author: Yuwei ZHAO

@brief Measure what one epoch of the reference CNN costs on the current machine, so that the epoch
       budget, the patience and the grid sizes of R4 can be checked against real numbers. It reads
       train songs only, never the test split, and trains for a few batches only (no result is kept).

@par Usage (from the repository root)
    python scripts/neural/nn_benchmark.py                       # device from scripts/configs/nn_common.yaml
    python scripts/neural/nn_benchmark.py --device cuda --batches 30 --out benchmark_cuda.json

@par Outputs
    A JSON report on stdout (and in --out): device, whether the cache was used, seconds to read a
    batch from the input pipeline, seconds per training batch, and the projected seconds per epoch
    and for a run of the reference CNN of the configured maximum number of epochs, and the number of trainable parameters.

@see documentation/overview/R4-allocation.md (sections 1.1 and 7), scripts/neural/nn_common.py
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root: `scripts` becomes importable
from scripts.neural import nn_common as nc


def synchronise(device: torch.device) -> None:
    """@brief Wait for queued GPU work so that the timings are honest."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def benchmark(device_name: str = "auto", batches: int = 20, seed: int = 42) -> dict:
    """@brief Time the input pipeline and the training step of the reference CNN.

    @param device_name  "auto", "cuda", "mps" or "cpu".
    @param batches      Number of training batches to time (after one warm-up batch).
    @param seed         Seed.
    @return Dictionary with the measurements.
    """
    cfg = nc.load_config()
    cnn = cfg["cnn"]
    device = nc.select_device(device_name if device_name != "auto" else cfg["device"])
    nc.set_seed(seed, cfg["deterministic"])
    table = nc.load_song_table("train")
    cache = nc.ROOT / cfg["logmel"]["cache_dir"]
    use_cache = bool(cfg["logmel"]["use_cache"]) and (cache / "cache_state.json").is_file()
    loader_fn = nc.make_logmel_loader(cache if use_cache else None)
    wanted = (batches + 1) * cnn["batch_size"]
    data = nc.LogMelDataset(table["song_id"][:wanted], table["y"][:wanted], loader_fn, train=True, seed=seed)
    loader = nc.make_loader(data, cnn["batch_size"], True, seed, cfg["num_workers"])
    model = nc.build_cnn(cnn["blocks"], cnn["base_channels"], cnn["dropout"]).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=cnn["lr"], weight_decay=cnn["weight_decay"])
    criterion = torch.nn.CrossEntropyLoss()
    read_seconds, step_seconds = [], []
    iterator = iter(loader)
    for index in range(batches + 1):
        began = time.perf_counter()
        x, y = next(iterator)
        read = time.perf_counter() - began
        began = time.perf_counter()
        x, y = x.to(device), y.to(device)
        optimiser.zero_grad(set_to_none=True)
        criterion(model(x), y).backward()
        optimiser.step()
        synchronise(device)
        step = time.perf_counter() - began
        if index > 0:                       # the first batch includes start-up costs
            read_seconds.append(read)
            step_seconds.append(step)
    per_batch = sum(read_seconds) / batches + sum(step_seconds) / batches
    n_batches = -(-len(table) // cnn["batch_size"])
    return {"device": str(device), "cache_used": use_cache, "batch_size": cnn["batch_size"], "timed_batches": batches,
            "read_seconds_per_batch": round(sum(read_seconds) / batches, 6),
            "train_step_seconds_per_batch": round(sum(step_seconds) / batches, 6),
            "train_batches_per_epoch": n_batches,
            "projected_seconds_per_epoch_train_only": round(per_batch * n_batches, 1),
            "projected_hours_for_max_epochs_train_only": round(per_batch * n_batches * cnn["max_epochs"] / 3600, 2),
            "trainable_parameters": nc.count_parameters(model), "torch": torch.__version__,
            "note": "validation passes add about 20 percent; the projection assumes the same speed for every batch"}


def main() -> None:
    """@brief Command-line entry point."""
    parser = argparse.ArgumentParser(description=__doc__.split("@par")[0])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    parser.add_argument("--batches", type=int, default=20)
    parser.add_argument("--out", type=Path, default=None, help="optional JSON file")
    args = parser.parse_args()
    report = benchmark(args.device, args.batches)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
