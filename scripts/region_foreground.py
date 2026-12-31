"""How much of each region of a bank lies inside the imaged object, from the ground truth.

The regions are a grid over the whole image (T1.1, D20), so any statistic over a bank's rows
includes air. Zhao et al. (arXiv 2607.13682) show a dispersion-error correlation falling
from 0.809 to 0.146 when the evaluation is restricted to the object. This writes what that
restriction needs, one row per (item, region):

    python scripts/region_foreground.py runs/<bank> --split test --out runs/<dir>/fg.parquet

* ``fg_coverage``: the share of the region inside the object's mask;
* ``fg_interior``: the share inside the mask eroded by ``--erode`` pixels, so a region at 1
  touches neither the skin line nor anything outside it.

**The mask reads the ground-truth slice only**, never a reconstruction, a score or an error.
It is one rule for every bank: smooth lightly, threshold at Otsu's value of the square root
of the image (the root stops a bright rim, coil flare on MRI or bone on CT, from pulling the
threshold into soft tissue), close small gaps, keep the largest connected piece, fill its
holes. Filling keeps the lungs and dark joint fluid, which are anatomy. Keeping the largest
piece drops the scanner table.

**Knees need the other rule.** Otsu splits a histogram in two, and on a fat-suppressed knee
the two halves are bright fluid and dark bone, not body and air. ``--noise-from DIR`` reads
the raw fastMRI file of each slice and keeps what stands 1.5 times above the noise, taken as
the 5th percentile of 16-pixel block means across the full width beside the knee.

The bank's own ``ann_coverage`` is a different thing and is not replaced: organs on
TotalSegmentator, *pathology boxes* on fastMRI+, and empty on M4Raw, which has neither.
``--montage`` draws the outlines, because a wrong mask has no other symptom.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy import ndimage

from caliber.data import build_dataset
from caliber.data.fastmri import image_from_kspace
from caliber.scorebank import read_bank, read_manifest
from caliber.scoring.regions import RegionGrid


def otsu(values: np.ndarray, bins: int = 256) -> float:
    """The threshold that maximises the between-class variance of a histogram."""
    counts, edges = np.histogram(values, bins=bins)
    centres = 0.5 * (edges[:-1] + edges[1:])
    below = np.cumsum(counts).astype(float)
    above = below[-1] - below
    mass = np.cumsum(counts * centres)
    ok = (below > 0) & (above > 0)
    between = np.zeros(bins)
    between[ok] = (below[ok] * above[ok]
                   * (mass[ok] / below[ok] - (mass[-1] - mass[ok]) / above[ok]) ** 2)
    return float(centres[int(np.argmax(between))])


def foreground(image: np.ndarray, closing: int = 3) -> np.ndarray:
    """The imaged object in one ground-truth slice (see the module docstring)."""
    image = np.asarray(image, dtype=float)
    if np.ptp(image) == 0:
        return np.zeros(image.shape, dtype=bool)
    root = np.sqrt(ndimage.gaussian_filter(image - image.min(), 1.0))
    mask = root > otsu(root)
    # Pad before closing: a body cut by the field of view must not lose its edge pixels.
    padded = ndimage.binary_closing(np.pad(mask, closing), iterations=closing)
    mask = padded[closing:-closing, closing:-closing] | mask
    labels, n = ndimage.label(mask)
    if n == 0:
        return mask
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return ndimage.binary_fill_holes(labels == int(np.argmax(sizes)))


def above_noise(full: np.ndarray, crop: tuple[int, int], factor: float = 1.5) -> np.ndarray:
    """The object in the centre crop of an uncropped magnitude image, by its noise level."""
    full = np.asarray(full, dtype=float)
    h, w = full.shape
    top, left = (h - crop[0]) // 2, (w - crop[1]) // 2
    band = full[top:top + crop[0] // 16 * 16, :w // 16 * 16]
    blocks = band.reshape(band.shape[0] // 16, 16, band.shape[1] // 16, 16).mean(axis=(1, 3))
    mask = ndimage.uniform_filter(full, 7) > factor * np.percentile(blocks, 5)
    mask = ndimage.binary_closing(mask, iterations=4) | mask
    labels, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = ndimage.binary_fill_holes(labels == int(np.argmax(sizes)))
    return mask[top:top + crop[0], left:left + crop[1]]


def interior(mask: np.ndarray, pixels: int) -> np.ndarray:
    """The mask eroded by ``pixels``. The image border is not treated as an edge."""
    if pixels < 1:
        return mask
    return ndimage.binary_erosion(mask, iterations=pixels, border_value=1)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("bank")
    ap.add_argument("--split", default="test", help="one side, or 'all'")
    ap.add_argument("--erode", type=int, default=5)
    ap.add_argument("--noise-from", default=None, metavar="DIR",
                    help="fastMRI only: folder of the raw .h5 files, for the noise-level rule")
    ap.add_argument("--montage", default=None, help="PNG of the first slices with outlines")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    cfg = read_manifest(args.bank)["config"]
    bank = read_bank(args.bank)
    if args.split != "all":
        bank = bank[bank["split"] == args.split]
    wanted = set(map(tuple, bank[["sample_id", "slice_idx"]].astype(
        {"sample_id": str, "slice_idx": int}).drop_duplicates().to_numpy().tolist()))
    grid = RegionGrid(image_shape=tuple(cfg["data"]["image_shape"]),
                      region_size=int(cfg["regions"]["size"]))
    spec = dict(cfg["data"]["dataset"])
    if args.split != "all":
        spec["keep_splits"] = args.split
    if spec["name"] in ("fastmri", "m4raw"):
        # A manifest without the key was written before it existed, when every MRI image had
        # its quadrants swapped (P-47). The mask has to be of the image the bank was built on.
        spec.setdefault("centred", False)
    dataset = build_dataset(spec)

    rows, shown = [], []
    for i in range(len(dataset)):
        item = dataset[i]
        key = (str(item.sample_id), int(item.slice_idx))
        if key not in wanted:
            continue
        image = item.image.detach().cpu().numpy()
        if args.noise_from:
            with h5py.File(Path(args.noise_from) / f"{Path(key[0]).stem}.h5", "r") as f:
                full = image_from_kspace(torch.from_numpy(f["kspace"][key[1]])).abs().numpy()
            mask = above_noise(full, image.shape)
        else:
            mask = foreground(image)
        inner = interior(mask, args.erode)
        rows.append(pd.DataFrame({
            "sample_id": key[0], "slice_idx": key[1], "region_id": np.arange(grid.n_regions),
            "fg_coverage": grid.mask_coverage(torch.from_numpy(mask)).numpy(),
            "fg_interior": grid.mask_coverage(torch.from_numpy(inner)).numpy(),
        }))
        if len(shown) < 24:
            shown.append((key[0], image, mask))
    if len(rows) != len(wanted):
        print(f"[fg] {len(rows)} of the bank's {len(wanted)} slices came back from the "
              "dataset; a partial mask would drop rows silently, so nothing is written",
              file=sys.stderr)
        return 1
    table = pd.concat(rows, ignore_index=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(out, index=False)
    share = table["fg_coverage"]
    print(f"[fg] {Path(args.bank).name}: {len(rows)} slices, {len(table):,} regions; "
          f"{(share >= 0.5).mean():.1%} at least half inside the object, "
          f"{(table['fg_interior'] >= 1).mean():.1%} wholly interior, "
          f"{(share == 0).mean():.1%} wholly outside; wrote {out}")

    if args.montage:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(4, 6, figsize=(15, 10))
        for ax in axes.ravel():
            ax.axis("off")
        for ax, (name, image, mask) in zip(axes.ravel(), shown, strict=False):
            ax.imshow(np.sqrt(image - image.min()), cmap="gray")
            if mask.any() and not mask.all():
                ax.contour(mask, levels=[0.5], colors="red", linewidths=1)
            ax.set_title(name[:18], fontsize=7)
        fig.tight_layout()
        fig.savefig(args.montage, dpi=70)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
