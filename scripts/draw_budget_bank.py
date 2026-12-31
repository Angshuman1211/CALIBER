"""How many posterior draws the score needs, on a real prior (Q3 caveat (a), ask A8).

`draw_budget.py` ruled 8 draws on a mock sampler with a planted tenfold contrast in spread,
and asked for the measurement to be repeated on a real solver. This is that, by Q3's own
statistic: the rank correlation between the score from a few draws and the score from many,
within one image, read at its worst trial. A conformal threshold consumes the ordering of
regions, so the ordering is what has to be stable.

    # 1. draw (GPU, resumable: one file per pair)
    python scripts/draw_budget_bank.py generate configs/experiments/<run>.yaml \
        --out runs/<dir> --max-subjects 6 --reference 64 --pool 32
    # 2. read
    python scripts/draw_budget_bank.py evaluate runs/<dir> --out runs/<dir>/draw_budget.csv

A bank keeps scores and not draws, so the draws are made here. They are **new** ones, under
seeds no bank uses. The budget's draws come from a pool of ``--pool`` and are never part of
the reference, so a trial cannot agree with the reference by sharing draws with it; trials at
one budget are disjoint blocks of the pool. Subjects are the first ones of the test split in
sorted order, one volume per patient, fixed before anything is drawn.

The reference is itself finite, which pulls every correlation down. ``evaluate`` prints the
correlation between its two halves, stepped up to its full length by Spearman-Brown, and that
is the ceiling a perfect budget would approach (its square root).
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from caliber.config import load_config
from caliber.data import build_dataset
from caliber.evaluation.baselines import posterior_dispersion
from caliber.operators.registry import OperatorRegistry
from caliber.runner import add_measurement_noise, item_seed
from caliber.scoring.attribution import spearman
from caliber.scoring.regions import RegionGrid
from caliber.scoring.score import (
    ScoreScales,
    ScoreWeights,
    combine_components,
    compute_score_components,
)
from caliber.solvers import build_solver

BUDGETS = (2, 4, 8, 16)
#: Trials per budget, as Q3 ran.
MAX_TRIALS = 5
#: Q3's criterion: the smallest budget whose worst trial clears this.
TOLERANCE = 0.95
QUANTITIES = ("score", "score_d42", "s_disagree", "s_dispersion", "s_free")
#: Added to the bank's seed, so the draws are not the bank's.
SEED_OFFSET = 7_919


def blocks(pool: int, budget: int, max_trials: int = MAX_TRIALS) -> list[slice]:
    """Disjoint runs of ``budget`` draws out of a pool."""
    return [slice(k * budget, (k + 1) * budget) for k in range(min(max_trials, pool // budget))]


def first_volume_per_patient(dataset, n: int) -> list[int]:
    """Indices of ``n`` items, one per patient, patients in sorted order."""
    patients = dataset.patient_index()
    first: dict[str, int] = {}
    for i, (key, _) in enumerate(dataset._index):
        sample = getattr(key, "stem", key)
        first.setdefault(str(patients[sample]), i)
    return [first[p] for p in sorted(first)[:n]]


def score_of(samples, y, op, grid, scales=None):
    comps = compute_score_components(samples, y, op, grid)
    # The scales are made on the CPU, and the bank may score on the GPU.
    comps = replace(comps, **{f.name: getattr(comps, f.name).cpu() for f in fields(comps)
                              if isinstance(getattr(comps, f.name), torch.Tensor)})
    scales = scales or ScoreScales.from_components(comps)
    values = {
        "score": combine_components(comps, ScoreWeights(), scales),
        "s_disagree": comps.s_disagree,
        "s_free": comps.s_free,
        "s_dispersion": posterior_dispersion(samples, grid, comps.ref_intensity),
    }
    return {k: v.detach().cpu().numpy().astype(float) for k, v in values.items()}, scales


def generate(args) -> int:
    cfg = load_config(args.config)
    shape = tuple(cfg["data"]["image_shape"])
    grid = RegionGrid(image_shape=shape, region_size=int(cfg["regions"]["size"]))
    ops = [op for op in OperatorRegistry.from_specs(cfg["experiment"]["operators"], shape)
           if not args.operators or op.descriptor().operator_id in args.operators]
    solver = build_solver(cfg["experiment"]["solver"])
    solver.max_draws_per_batch = args.batch
    dataset = build_dataset({**cfg["data"]["dataset"], "keep_splits": "test"})
    device = cfg["run"].get("scoring_device") or "cpu"
    out = Path(args.out) / "pairs"
    out.mkdir(parents=True, exist_ok=True)
    picks = first_volume_per_patient(dataset, args.max_subjects)
    print(f"[budget] {len(picks)} patients x {len(ops)} operators, {args.reference} + "
          f"{args.pool} draws each", flush=True)
    for i in picks:
        item = dataset[i]
        for op in ops:
            oid = op.descriptor().operator_id
            path = out / f"{item.sample_id}_{oid}.parquet"
            if path.is_file():
                continue
            t0 = time.time()
            seed = item_seed(int(cfg["run"].get("seed", 0)) + SEED_OFFSET, item.sample_id,
                             item.slice_idx, oid)
            sigma = float(op.descriptor().params.get("noise_sigma", 0.0) or 0.0)
            y = add_measurement_noise(op.forward(item.image), sigma, seed)
            draws = solver.sample(y, op, n_samples=args.reference + args.pool, seed=seed)
            if not bool(torch.isfinite(draws).all()):
                print(f"[budget] {item.sample_id} {oid}: non-finite draws, skipped",
                      file=sys.stderr, flush=True)
                continue
            draws, y = draws.to(device), y.to(device)
            reference, pool = draws[: args.reference], draws[args.reference:]
            half = args.reference // 2
            ref, scales = score_of(reference, y, op, grid)
            frames = [pd.DataFrame(ref).assign(budget=args.reference, trial=0, role="reference")]
            for k, part in enumerate((reference[:half], reference[half:2 * half])):
                frames.append(pd.DataFrame(score_of(part, y, op, grid, scales)[0]).assign(
                    budget=half, trial=k, role="half"))
            for budget in BUDGETS:
                for k, part in enumerate(blocks(args.pool, budget)):
                    frames.append(pd.DataFrame(score_of(pool[part], y, op, grid, scales)[0])
                                  .assign(budget=budget, trial=k, role="budget"))
            table = pd.concat(frames)
            table["region_id"] = table.index
            table["sample_id"], table["operator_id"] = str(item.sample_id), oid
            table.to_parquet(path, index=False)
            print(f"[budget] {item.sample_id} {oid} {time.time() - t0:.0f} s", flush=True)
    print("[budget] done", flush=True)
    return 0


def with_d42_score(pair: pd.DataFrame) -> pd.DataFrame:
    """Add the score as D42 defines it, half `s_free` and half `s_disagree`.

    ``score`` is the library default, equal thirds with the residual in it, because that is
    what the coverage scripts compute. The scales are the reference's, as `score_of` sets them.
    """
    ref = pair[pair["role"] == "reference"]
    return pair.assign(score_d42=sum(0.5 * pair[c] / ref[c].abs().quantile(0.75)
                                     for c in ("s_free", "s_disagree")))


def correlations(pair: pd.DataFrame, quantity: str) -> tuple[pd.DataFrame, float]:
    """Every trial's rank correlation with the reference, and the reference's reliability."""
    ref = pair[pair["role"] == "reference"].sort_values("region_id")[quantity].to_numpy()
    rows = [{"budget": b, "trial": t,
             "rho": spearman(g.sort_values("region_id")[quantity].to_numpy(), ref)}
            for (b, t), g in pair[pair["role"] == "budget"].groupby(["budget", "trial"])]
    halves = [g.sort_values("region_id")[quantity].to_numpy()
              for _, g in pair[pair["role"] == "half"].groupby("trial")]
    r = spearman(*halves)
    return pd.DataFrame(rows), 2 * r / (1 + r)


def evaluate(args) -> int:
    files = sorted((Path(args.dir) / "pairs").glob("*.parquet"))
    if not files:
        print(f"[budget] no pairs under {args.dir}", file=sys.stderr)
        return 1
    trials, ceilings = [], []
    for path in files:
        pair = with_d42_score(pd.read_parquet(path))
        key = {"sample_id": pair["sample_id"].iloc[0], "operator_id": pair["operator_id"].iloc[0]}
        for q in QUANTITIES:
            rows, reliability = correlations(pair, q)
            trials.append(rows.assign(quantity=q, **key))
            ceilings.append({"quantity": q, "ceiling": np.sqrt(max(reliability, 0.0)), **key})
    t, c = pd.concat(trials, ignore_index=True), pd.DataFrame(ceilings)
    print(f"[budget] {len(files)} pairs, {t['sample_id'].nunique()} patients, "
          f"{t['operator_id'].nunique()} operators; rank correlation with the reference, "
          "within one image")
    for q in QUANTITIES:
        g = t[t["quantity"] == q].groupby("budget")["rho"]
        ceiling = c[c["quantity"] == q]["ceiling"]
        print(f"\n[budget] {q}: ceiling set by the finite reference, median "
              f"{ceiling.median():.3f}, lowest pair {ceiling.min():.3f}")
        print(f"{'draws':>6}{'mean':>9}{'median':>9}{'5th pct':>9}{'worst':>9}"
              f"{'trials >= ' + str(TOLERANCE):>16}")
        for budget, v in g:
            print(f"{budget:>6}{v.mean():>9.3f}{v.median():>9.3f}{v.quantile(0.05):>9.3f}"
                  f"{v.min():>9.3f}{(v >= TOLERANCE).mean():>16.1%}")
        ok = [b for b, v in g if v.min() >= TOLERANCE]
        print(f"[budget] smallest budget whose worst trial clears {TOLERANCE}: "
              f"{min(ok) if ok else 'none measured'}")
    by_op = (t[t["quantity"] == "score"].groupby(["operator_id", "budget"])["rho"]
             .agg(["mean", "min"]).unstack("budget").round(3))
    print("\n[budget] the score, by operator\n" + by_op.to_string())
    if args.out:
        t.to_csv(args.out, index=False)
        print(f"[budget] wrote {args.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("config")
    g.add_argument("--out", required=True)
    g.add_argument("--max-subjects", type=int, default=6)
    g.add_argument("--operators", nargs="*", default=None)
    g.add_argument("--reference", type=int, default=64)
    g.add_argument("--pool", type=int, default=32)
    g.add_argument("--batch", type=int, default=4,
                   help="draws per GPU batch; each draw has its own seed, so this changes memory "
                        "and not the draws")
    e = sub.add_parser("evaluate")
    e.add_argument("dir")
    e.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    return generate(args) if args.command == "generate" else evaluate(args)


if __name__ == "__main__":
    raise SystemExit(main())
