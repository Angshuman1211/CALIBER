"""Regenerate a bank's reconstructions for chosen pairs, and check them against the bank.

A bank keeps scores, not images: `run.cache_reconstructions` saves the first few pairs and
no more. Anything that needs the reconstruction itself (an image-domain criterion such as
sFRC, a figure) therefore has to make it again. A bank is a function of its config (D-041):
the seed of an (item, operator) pair is a keyed digest of its ids, so the same config gives
the same draws in any process. This script re-runs the solver for the pairs asked for, in
the runner's own order of operations, and then recomputes the bank's columns from the new
draws and compares them with the stored rows, region by region. The rule for "these are
the bank's draws" is the one `dispersion_baseline.py` already uses: the 99th percentile of
the relative difference in `s_disagree` is within 1e-2. A pair that fails it is reported,
and its file is still written: on CT the null-space projection is a stopped CG that does
not always return the same numbers twice on a GPU, and the solver calls it at every step
(P-46), so the draws come back as the bank's only up to that. The recomputed `err_free` and `err_total`
are saved with each image, so a reader can use the columns of the image it is reading.

    python scripts/regenerate_reconstructions.py configs/experiments/w12_ct_lidc_gpu.yaml \
        runs/w12_ct_lidc_gpu-<hash> --split test --max-subjects 20 --out runs/<dir>

Subjects are taken in sorted order of `sample_id`, so the subset is fixed before anything is
computed. The loop is subject-major and resumable: a pair whose file exists is skipped.
Each file holds the posterior mean and the ground truth as float32, the draws as float16,
and the per-region `err_free` and `err_total` recomputed from these draws.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch

from caliber.config import load_config
from caliber.data import build_dataset
from caliber.operators.registry import OperatorRegistry
from caliber.runner import add_measurement_noise, item_seed
from caliber.scorebank import read_bank
from caliber.scoring.labels import compute_region_truth
from caliber.scoring.regions import RegionGrid
from caliber.scoring.score import compute_score_components
from caliber.solvers import build_solver

CHECKED = ("s_disagree", "err_free", "s_free", "err_total", "free_content")
FIELDS = ["sample_id", "slice_idx", "operator_id", "seed", "seconds",
          *[f"{stat}_{c}" for c in CHECKED for stat in ("median_rel", "p99_rel")], "matches"]

#: The draws are the bank's when the 99th percentile of the per-region relative difference
#: in ``s_disagree`` is within this (`dispersion_baseline.py`'s rule). D-041 makes the draws
#: a function of the config; it does not make floating-point reductions identical across
#: processes on a GPU. The other columns are recorded beside it and do not gate.
TOLERANCE = 1e-2
GATE = "s_disagree"


def relative_gap(new: np.ndarray, old: np.ndarray) -> tuple[float, float]:
    """Median and 99th percentile of the per-region relative difference."""
    rel = np.abs(new - old) / np.maximum(np.abs(old), 1e-12)
    return float(np.median(rel)), float(np.quantile(rel, 0.99))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("config")
    ap.add_argument("bank")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-subjects", type=int, default=None)
    ap.add_argument("--operators", nargs="*", default=None, help="operator ids; default all")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    experiment, run_cfg = cfg["experiment"], cfg.get("run", {})
    image_shape = tuple(cfg["data"]["image_shape"])
    registry = OperatorRegistry.from_specs(experiment["operators"], image_shape)
    solver = build_solver(experiment["solver"])
    grid = RegionGrid(image_shape=image_shape, region_size=int(cfg["regions"]["size"]))
    n_posterior = int(experiment.get("n_posterior", 8))
    seed = int(run_cfg.get("seed", 0))
    scoring_device = run_cfg.get("scoring_device")

    bank = read_bank(args.bank)
    bank = bank[bank["split"] == args.split]
    dataset = build_dataset(cfg["data"]["dataset"])
    items = [it for it in dataset.take(run_cfg.get("limit")) if it.split == args.split]
    subjects = sorted({str(it.sample_id) for it in items})
    if args.max_subjects:
        subjects = subjects[: args.max_subjects]
    items = sorted((it for it in items if str(it.sample_id) in set(subjects)),
                   key=lambda it: (str(it.sample_id), int(it.slice_idx)))
    ops = [op for op in registry
           if args.operators is None or op.descriptor().operator_id in args.operators]
    print(f"[regen] {len(subjects)} subjects of split {args.split!r}, {len(ops)} operators, "
          f"{len(items) * len(ops)} pairs", flush=True)

    out = Path(args.out)
    (out / "recons").mkdir(parents=True, exist_ok=True)
    log = out / "regenerated.csv"
    new_log = not log.is_file()
    started, n_new = time.time(), 0
    with log.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_log:
            writer.writeheader()
        for item in items:
            for op in ops:
                desc = op.descriptor()
                path = out / "recons" / f"{item.sample_id}_{item.slice_idx}_{desc.operator_id}.npz"
                if path.is_file():
                    continue
                t0 = time.time()
                seed_here = item_seed(seed, item.sample_id, item.slice_idx, desc.operator_id)
                sigma = float(desc.params.get("noise_sigma", 0.0) or 0.0)
                y = add_measurement_noise(op.forward(item.image), sigma, seed_here)
                samples = solver.sample(y, op, n_samples=n_posterior, seed=seed_here)
                if not bool(torch.isfinite(samples).all()):
                    samples = solver.sample(y, op, n_samples=n_posterior, seed=seed_here)
                s_in, y_in, x_in, ann_in = samples, y, item.image, item.annotation
                if scoring_device:
                    s_in, y_in, x_in = (t.to(scoring_device) for t in (samples, y, item.image))
                    ann_in = None if ann_in is None else ann_in.to(scoring_device)
                components = compute_score_components(s_in, y_in, op, grid)
                truth = compute_region_truth(s_in, x_in, op, grid, ann_in,
                                             components.ref_intensity)
                new = {"s_free": components.s_free, "s_disagree": components.s_disagree,
                       "err_free": truth.err_free, "err_total": truth.err_total,
                       "free_content": truth.free_content}
                rows = bank[(bank["sample_id"].astype(str) == str(item.sample_id))
                            & (bank["slice_idx"] == int(item.slice_idx))
                            & (bank["operator_id"] == desc.operator_id)].sort_values("region_id")
                gaps = {c: (float("nan"), float("nan")) for c in CHECKED}
                if len(rows) == grid.n_regions:
                    gaps = {c: relative_gap(new[c].detach().cpu().numpy().astype(float),
                                            rows[c].to_numpy(dtype=float)) for c in CHECKED}
                matches = bool(np.isfinite(gaps[GATE][1]) and gaps[GATE][1] <= TOLERANCE)
                draws = samples.detach().cpu().numpy()
                np.savez_compressed(
                    path,
                    mean=draws.mean(axis=0).astype(np.float32),
                    truth=item.image.detach().cpu().numpy().astype(np.float32),
                    samples=draws.astype(np.float16),
                    err_free=new["err_free"].detach().cpu().numpy().astype(np.float32),
                    err_total=new["err_total"].detach().cpu().numpy().astype(np.float32),
                )
                writer.writerow({"sample_id": item.sample_id, "slice_idx": int(item.slice_idx),
                                 "operator_id": desc.operator_id, "seed": seed_here,
                                 "seconds": round(time.time() - t0, 1),
                                 **{f"median_rel_{c}": f"{g[0]:.3e}" for c, g in gaps.items()},
                                 **{f"p99_rel_{c}": f"{g[1]:.3e}" for c, g in gaps.items()},
                                 "matches": matches})
                fh.flush()
                n_new += 1
                print(f"[regen] {n_new:>4} {item.sample_id} {desc.operator_id:<34} "
                      f"{time.time() - t0:5.0f} s  s_disagree p99 gap {gaps[GATE][1]:.1e}  "
                      f"{'ok' if matches else 'DOES NOT MATCH THE BANK'}", flush=True)
    print(f"[regen] {n_new} new pairs in {(time.time() - started) / 60:.1f} min; log {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
