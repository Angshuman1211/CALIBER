"""sFRC against `err_free`: does an image-domain criterion agree with the bank's label?

sFRC (Kc et al., arXiv 2603.04673; `caliber.evaluation.sfrc`) marks a patch where the
reconstruction and its reference stop agreeing at too low a spatial frequency. `err_free`
is the magnitude of the error in the operator's null space. They are built on different
things, so their agreement is a check on the label that the label's own arithmetic cannot
supply (D104, D108).

    python scripts/regenerate_reconstructions.py <config> <bank> --max-subjects 20 --out <dir>
    python scripts/sfrc_check.py <bank> <dir> --out <dir>/sfrc

**What this is and is not.** sFRC's hallucination threshold `x_ht` is meant to be set from
regions an expert has confirmed. There is no such annotation here, and setting it from
null-space reasoning would tune the check on the premise it is checking (D108). So the
primary numbers use no `x_ht` at all: the rank agreement between the patch statistic
`x_ct` and the patch's `err_free`, and how well `x_ct` separates the patches the label
marks. The agreement at fixed `x_ht` values is printed beside them for the authors' CT
value and two around it. None of it is external validation of the label; it is a
consistency check between two criteria.

Fixed before any number was read: the authors' CT settings (64-pixel patches,
non-overlapping, FRC threshold 0.5, Hann window, their air rule), the reconstruction
judged (the posterior mean, which is what `err_free` is computed on), the reference (the
ground-truth slice), the label (`err_free` above its design-split quantile, the label the
bank's coverage numbers use, applied to the patch's own `err_free`, which is the RMS of its
regions'), and the interval (subjects resampled whole). Operators are never pooled.

One thing was changed after a dry run on a single subject, before any run that is
reported: the patch label was first "any of its sixteen regions is positive", and every
tissue patch came out positive, so it could not be compared with anything. An AUROC is
printed only where both classes hold at least `MIN_CLASS` patches.

**Added after the result was read.** The comparison above came out with the opposite sign
to agreement, on the first seven subjects and then on all of them. The last table printed
is the reading of why, and it is exploratory: `x_ct` against the patch's own contrast (the
standard deviation of the reference) and against the truth's hidden content
(`free_content`), against the two errors taken relative to those, and against `err_free`
with the content held fixed (a partial rank correlation). The Fourier ring correlation is
normalised by the power of both patches, so it is a relative measure; `err_free` is an
absolute magnitude. None of the settings above was changed for it.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from caliber.evaluation import sfrc
from caliber.evaluation.bank import design_quantile
from caliber.scorebank import read_bank

X_HT = (0.25, sfrc.CT_X_HT_FRACTION_OF_NYQUIST, 0.5)
#: Fewest patches in each class before an AUROC or a kappa is printed (attribution.py's
#: MIN_CLASS_FOR_AUC).
MIN_CLASS = 12


def auroc(score: np.ndarray, positive: np.ndarray) -> float:
    positive = np.asarray(positive, dtype=bool)
    n_pos, n_neg = int(positive.sum()), int((~positive).sum())
    if min(n_pos, n_neg) < MIN_CLASS:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def rho(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 3 or np.ptp(rankdata(a)) == 0 or np.ptp(rankdata(b)) == 0:
        return float("nan")
    return float(spearmanr(a, b).statistic)


def partial_rho(a: np.ndarray, b: np.ndarray, given: np.ndarray) -> float:
    """Rank correlation of ``a`` and ``b`` with the ranks of ``given`` regressed out of both."""
    if len(a) < 4:
        return float("nan")
    ra, rb, rc = (rankdata(v) for v in (a, b, given))
    if min(np.ptp(ra), np.ptp(rb), np.ptp(rc)) == 0:
        return float("nan")
    res_a = ra - np.polyval(np.polyfit(rc, ra, 1), rc)
    res_b = rb - np.polyval(np.polyfit(rc, rb, 1), rc)
    if np.ptp(res_a) == 0 or np.ptp(res_b) == 0:
        return float("nan")
    return float(np.corrcoef(res_a, res_b)[0, 1])


def column(name: str):
    """``frame -> frame[name]`` as an array."""
    def values(d: pd.DataFrame) -> np.ndarray:
        return d[name].to_numpy()
    return values


def relative_err_free(d: pd.DataFrame) -> np.ndarray:
    return d["err_free"].to_numpy() / np.maximum(d["free_content"].to_numpy(), 1e-12)


def relative_pixel_error(d: pd.DataFrame) -> np.ndarray:
    return d["pixel_rms_error"].to_numpy() / np.maximum(d["reference_std"].to_numpy(), 1e-12)


def rho_with(values):
    """``frame -> rho(x_ct, values(frame))``, for the bootstrap."""
    def stat(d: pd.DataFrame) -> float:
        return rho(d["x_ct"].to_numpy(), values(d))
    return stat


def rho_holding_content(d: pd.DataFrame) -> float:
    return partial_rho(d["x_ct"].to_numpy(), d["err_free"].to_numpy(),
                       d["free_content"].to_numpy())


def auroc_of_label(d: pd.DataFrame) -> float:
    return auroc(-d["x_ct"].to_numpy(), d["positive"].to_numpy())


def kappa(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if min(int(b.sum()), int((~b).sum())) < MIN_CLASS:
        return float("nan")
    agree = float((a == b).mean())
    chance = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return float("nan") if chance >= 1.0 else (agree - chance) / (1.0 - chance)


def interval(frame: pd.DataFrame, stat, n_boot: int, seed: int) -> tuple[float, float]:
    """95% interval for ``stat(frame)``, resampling subjects whole."""
    groups = [g for _, g in frame.groupby("sample_id")]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        value = stat(pd.concat([groups[i] for i in pick], ignore_index=True))
        if np.isfinite(value):
            draws.append(value)
    if len(draws) < n_boot // 2:
        return float("nan"), float("nan")
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def patch_table(bank: pd.DataFrame, recon_dir: Path, label_threshold: float, args) -> pd.DataFrame:
    log = pd.read_csv(recon_dir / "regenerated.csv")
    ok = log["matches"].astype(str).str.lower().eq("true")
    print(f"[sfrc] recons    {len(log)} regenerated pairs; {int(ok.sum())} reproduce the bank's "
          f"s_disagree to 1e-2 at the 99th percentile; median over pairs of the median "
          f"relative difference in err_free {log['median_rel_err_free'].median():.1e}")
    print(f"[sfrc] recons    err_free of the regenerated image against the bank's, per-region "
          f"relative difference: median over pairs {log['median_rel_err_free'].median():.1e}, "
          f"worst pair's 99th percentile {log['p99_rel_err_free'].max():.1e}")
    if args.matched_only:
        log = log[ok]
        print(f"[sfrc] recons    reading the {len(log)} pairs inside the tolerance only "
              "(--matched-only)")
    region = int(round(float(np.sqrt(bank["region_area"].iloc[0]))))
    span = args.patch // region
    rows = []
    for rec in log.itertuples():
        path = recon_dir / "recons" / f"{rec.sample_id}_{rec.slice_idx}_{rec.operator_id}.npz"
        if not path.is_file():
            continue
        data = np.load(path)
        restored = (data["mean"] if args.image == "mean"
                    else data["samples"][0].astype(np.float32))
        reference = data["truth"]
        cells = bank[(bank["sample_id"].astype(str) == str(rec.sample_id))
                     & (bank["slice_idx"] == rec.slice_idx)
                     & (bank["operator_id"] == rec.operator_id)]
        n_side = int(cells["region_row"].max()) + 1
        grid = {c: np.full((n_side, n_side), np.nan)
                for c in ("err_free", "err_total", "free_content")}
        for c, g in grid.items():
            g[cells["region_row"].to_numpy(), cells["region_col"].to_numpy()] = (
                cells[c].to_numpy(dtype=float))
        for p in sfrc.scan(restored, reference, patch=args.patch, stride=args.stride,
                           threshold=args.frc_threshold, hann=not args.no_hann,
                           max_value=float(args.max_value)):
            r0, c0 = p["top"] // region, p["left"] // region
            block = (slice(r0, r0 + span), slice(c0, c0 + span))
            e = grid["err_free"][block]
            patch_err = float(np.sqrt(np.mean(e ** 2)))
            own = (float(np.sqrt(np.mean(data["err_free"].reshape(n_side, n_side)[block] ** 2)))
                   if "err_free" in data else float("nan"))
            pixels = (slice(p["top"], p["top"] + args.patch),
                      slice(p["left"], p["left"] + args.patch))
            ref_patch = np.asarray(reference[pixels], dtype=float)
            diff = np.asarray(restored[pixels], dtype=float) - ref_patch
            rows.append({
                "sample_id": str(rec.sample_id), "operator_id": rec.operator_id,
                "top": p["top"], "left": p["left"], "x_ct": p["x_ct"], "tissue": p["tissue"],
                "err_free": patch_err, "err_free_regenerated": own,
                "err_total": float(np.sqrt(np.mean(grid["err_total"][block] ** 2))),
                "free_content": float(np.sqrt(np.mean(grid["free_content"][block] ** 2))),
                "reference_std": float(ref_patch.std()),
                "pixel_rms_error": float(np.sqrt(np.mean(diff ** 2))),
                "positive": bool(patch_err > label_threshold),
                "region_positive_share": float((e > label_threshold).mean()),
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bank")
    ap.add_argument("recon_dir", help="output of regenerate_reconstructions.py")
    ap.add_argument("--patch", type=int, default=sfrc.CT_PATCH)
    ap.add_argument("--stride", type=int, default=None, help="default: the patch size")
    ap.add_argument("--frc-threshold", type=float, default=sfrc.CT_FRC_THRESHOLD)
    ap.add_argument("--no-hann", action="store_true")
    ap.add_argument("--image", choices=("mean", "first"), default="mean",
                    help="the posterior mean (what err_free is computed on) or one draw")
    ap.add_argument("--max-value", type=float, default=1.0,
                    help="the image range's top, for the air rule")
    ap.add_argument("--matched-only", action="store_true",
                    help="read only the pairs whose regenerated s_disagree is inside the tolerance")
    ap.add_argument("--err-from", choices=("bank", "image"), default="bank",
                    help="read err_free and the label from the bank's row, or from the same "
                         "reconstruction sFRC is given (ask A7)")
    ap.add_argument("--label-quantile", type=float, default=0.75)
    ap.add_argument("--n-boot", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="prefix for the two CSVs")
    args = ap.parse_args(argv)

    bank = read_bank(args.bank)
    threshold = design_quantile(bank, "err_free", args.label_quantile)
    print(f"[sfrc] bank      {Path(args.bank).name}")
    print(f"[sfrc] label     err_free > {threshold:.4f} (q={args.label_quantile:g} on the design "
          "split), applied to the patch's own err_free")
    print(f"[sfrc] sFRC      patch {args.patch}, stride {args.stride or args.patch}, FRC threshold "
          f"{args.frc_threshold:g}, Hann {'off' if args.no_hann else 'on'}, image: posterior "
          f"{'mean' if args.image == 'mean' else 'draw 0'}; x_ct in fractions of Nyquist")
    print("[sfrc] scope     a consistency check between two criteria. x_ht is not tuned and "
          "there is no expert annotation, so this is not external validation (D108)")
    table = patch_table(bank, Path(args.recon_dir), threshold, args)
    if table.empty:
        print("[sfrc] no regenerated pairs to read", file=sys.stderr)
        return 1
    print(f"[sfrc] rows      {len(table):,} patches, {table['sample_id'].nunique()} subjects, "
          f"{table['operator_id'].nunique()} operators; {table['tissue'].mean():.1%} pass the "
          "air rule")

    own = table["err_free_regenerated"]
    if own.notna().all():
        read = table["tissue"] & ~table["x_ct"].isna()
        flips = (own > threshold) != table["positive"]
        print(f"[sfrc] label     {int(flips[read].sum())} of {int(read.sum()):,} tissue patches "
              "change label between the bank's err_free and the image's own")
    if args.err_from == "image":
        if own.isna().any():
            print("[sfrc] these reconstructions carry no err_free of their own", file=sys.stderr)
            return 1
        table["err_free"], table["positive"] = own, own > threshold
    print(f"[sfrc] err_free  from {'the bank' if args.err_from == 'bank' else 'the same image'}")

    summary = []
    for op, frame in table.groupby("operator_id"):
        t = frame[frame["tissue"] & ~frame["x_ct"].isna()].reset_index(drop=True)
        x = t["x_ct"].to_numpy()
        row = {
            "operator_id": op, "patches": len(frame), "tissue": len(t),
            "never_crosses": float(np.isinf(x).mean()),
            "x_ct_median": float(np.median(x)),
            "positive_rate": float(t["positive"].mean()),
            "rho_err_free": rho(x, t["err_free"].to_numpy()),
            "rho_err_total": rho(x, t["err_total"].to_numpy()),
            "auroc_label": auroc(-x, t["positive"].to_numpy()),
            "rho_err_free_regenerated": rho(x, t["err_free_regenerated"].to_numpy())
            if t["err_free_regenerated"].notna().all() else float("nan"),
        }
        row["rho_err_free_lo"], row["rho_err_free_hi"] = interval(
            t, rho_with(column("err_free")), args.n_boot, args.seed)
        row["rho_err_total_lo"], row["rho_err_total_hi"] = interval(
            t, rho_with(column("err_total")), args.n_boot, args.seed)
        row["auroc_label_lo"], row["auroc_label_hi"] = interval(
            t, auroc_of_label, args.n_boot, args.seed)
        # exploratory, added after the result was read (see the docstring)
        content = t["free_content"].to_numpy()
        row["rho_free_content"] = rho(x, content)
        row["rho_reference_std"] = rho(x, t["reference_std"].to_numpy())
        row["rho_err_free_and_content"] = rho(t["err_free"].to_numpy(), content)
        row["rho_relative_err_free"] = rho(x, relative_err_free(t))
        row["rho_relative_err_free_lo"], row["rho_relative_err_free_hi"] = interval(
            t, rho_with(relative_err_free), args.n_boot, args.seed)
        row["rho_relative_pixel_error"] = rho(x, relative_pixel_error(t))
        row["rho_relative_pixel_error_lo"], row["rho_relative_pixel_error_hi"] = interval(
            t, rho_with(relative_pixel_error), args.n_boot, args.seed)
        row["partial_rho_err_free"] = rho_holding_content(t)
        row["partial_rho_err_free_lo"], row["partial_rho_err_free_hi"] = interval(
            t, rho_holding_content, args.n_boot, args.seed)
        for x_ht in X_HT:
            flag = sfrc.marked(x, np.ones(len(t), dtype=bool), x_ht)
            row[f"marked_{x_ht:.3f}"] = float(flag.mean())
            row[f"kappa_{x_ht:.3f}"] = kappa(flag, t["positive"].to_numpy())
        summary.append(row)
    out = pd.DataFrame(summary)

    def short(op: str) -> str:
        return op.replace("ct.", "").replace(".dfull", "")

    print("\n[sfrc] x_ct against the bank, tissue patches, per operator "
          "(agreement means NEGATIVE rho: a lower cutoff with a larger error)")
    print(f"{'operator':<26}{'n':>5}{'x_ct med':>10}{'no cross':>10}{'pos rate':>10}"
          f"{'rho err_free [95%]':>28}{'rho err_total [95%]':>28}{'AUROC label [95%]':>26}")
    def cell(r, name: str, width: int, signed: bool = True) -> str:
        fmt = "+.3f" if signed else ".3f"
        lo, hi = getattr(r, f"{name}_lo"), getattr(r, f"{name}_hi")
        text = f"{getattr(r, name):{fmt}} [{lo:{fmt}}, {hi:{fmt}}]"
        return f"{text:>{width}}"

    for r in out.itertuples():
        print(f"{short(r.operator_id):<26}{r.tissue:>5}{r.x_ct_median:>10.3f}"
              f"{r.never_crosses:>10.1%}{r.positive_rate:>10.1%}"
              f"{cell(r, 'rho_err_free', 28)}{cell(r, 'rho_err_total', 28)}"
              f"{cell(r, 'auroc_label', 26, signed=False)}")
    print("\n[sfrc] marked at a fixed x_ht (fraction of Nyquist), and Cohen's kappa with the "
          f"label ({sfrc.CT_X_HT_FRACTION_OF_NYQUIST:.3f} is the authors' CT value)")
    print(f"{'operator':<26}"
          + "".join(f"{f'marked {x:.3f}':>14}{f'kappa {x:.3f}':>13}" for x in X_HT))
    for _, r in out.iterrows():
        print(f"{short(r['operator_id']):<26}" + "".join(
            f"{r[f'marked_{x:.3f}']:>14.1%}{r[f'kappa_{x:.3f}']:>+13.3f}" for x in X_HT))
    med = out[["rho_err_free", "rho_err_total", "auroc_label"]].median()
    clear = int((out["rho_err_free_hi"] < 0).sum())
    above = int((out["rho_err_free_lo"] > 0).sum())
    print(f"\n[sfrc] medians over {len(out)} operators: rho(x_ct, err_free) "
          f"{med['rho_err_free']:+.3f}, rho(x_ct, err_total) {med['rho_err_total']:+.3f}, "
          f"AUROC for the label {med['auroc_label']:.3f}")
    print(f"[sfrc] rho(x_ct, err_free): interval below zero at {clear} of {len(out)} operators, "
          f"above zero at {above}")
    shift = (out["rho_err_free_regenerated"] - out["rho_err_free"]).abs().max()
    print("[sfrc] with err_free recomputed from the image sFRC read, instead of the bank's row, "
          f"rho moves by at most {shift:.3f} at any operator")

    print("\n[sfrc] EXPLORATORY, added after the result was read: what x_ct follows "
          "(rank correlations, tissue patches)")
    print(f"{'operator':<26}{'content':>9}{'ref std':>9}{'err~content':>13}"
          f"{'err_free / content [95%]':>28}{'pixel error / ref std [95%]':>30}"
          f"{'err_free | content [95%]':>28}")
    for r in out.itertuples():
        print(f"{short(r.operator_id):<26}{r.rho_free_content:>+9.3f}"
              f"{r.rho_reference_std:>+9.3f}{r.rho_err_free_and_content:>+13.3f}"
              f"{cell(r, 'rho_relative_err_free', 28)}{cell(r, 'rho_relative_pixel_error', 30)}"
              f"{cell(r, 'partial_rho_err_free', 28)}")
    m = out[["rho_free_content", "rho_reference_std", "rho_err_free_and_content",
             "rho_relative_err_free", "rho_relative_pixel_error", "partial_rho_err_free"]].median()
    print(f"[sfrc] medians: x_ct with content {m.iloc[0]:+.3f}, with the reference's contrast "
          f"{m.iloc[1]:+.3f}; err_free with content {m.iloc[2]:+.3f}; x_ct with err_free / "
          f"content {m.iloc[3]:+.3f}, with pixel error / contrast {m.iloc[4]:+.3f}, with "
          f"err_free at fixed content {m.iloc[5]:+.3f}")
    below = {c: int((out[f"{c}_hi"] < 0).sum()) for c in
             ("rho_relative_err_free", "rho_relative_pixel_error", "partial_rho_err_free")}
    print(f"[sfrc] interval below zero: err_free / content at {below['rho_relative_err_free']} "
          f"of {len(out)} operators, pixel error / contrast at "
          f"{below['rho_relative_pixel_error']}, err_free at fixed content at "
          f"{below['partial_rho_err_free']}")
    if args.out:
        prefix = Path(args.out)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(f"{prefix}_patches.csv", index=False)
        out.to_csv(f"{prefix}_per_operator.csv", index=False)
        print(f"[sfrc] wrote {prefix}_patches.csv and {prefix}_per_operator.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
