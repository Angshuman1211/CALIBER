"""sFRC: scanning Fourier ring correlation, an image-domain hallucination criterion.

Kc, Zeng, Soni and Badano (arXiv 2603.04673; code at github.com/DIDSR/sfrc, MIT). A
restored image and its reference are cut into patches. For each patch pair the Fourier
ring correlation is computed, and the spatial frequency at which it first meets a
threshold ``Y`` is the patch's statistic ``x_ct``. A patch whose ``x_ct`` is at or below
a hallucination threshold ``x_ht`` is marked: the two images stop agreeing at a frequency
lower than the one the system should resolve.

It is an evaluation criterion, like ``err_free``: it needs the reference. It reads the
whole image, where ``err_free`` reads the null-space component, and it reads agreement by
frequency, where ``err_free`` reads a magnitude. Those two differences are why it is
worth comparing with (D104, D108).

This follows the authors' code as their CT command runs it, and says where it does not:

* patches are min-max normalised to [0, 1] one at a time, each image separately;
* rings are one Fourier index wide, formed as the authors form them (the mean of the
  sum over ``floor(d) == i`` and the sum over ``ceil(d) == i``), out to the inscribed
  circle, so ``L / 2`` rings for a patch of side ``L``;
* the correlation is ``|Re sum(F1 conj F2)| / sqrt(sum|F1|^2 sum|F2|^2)``;
* ``x_ct`` is the first place the piecewise-linear curve meets ``Y`` from the
  low-frequency side, with the last ring dropped, and is infinite if it never does;
* a patch is skipped as air when the reference patch fails the authors' rule
  (:func:`passes_air_rule`); a skipped patch is never marked.

Two departures. The frequency axis is returned as a **fraction of Nyquist**, not in
cycles/mm, so a threshold does not depend on the pixel size; the authors' CT threshold of
0.33 cycles/mm at 0.48 mm is 0.317 of Nyquist. And the Hann window is the separable
two-dimensional one: the line in the authors' code multiplies the row-weighted patch by
its own transpose, which is not a window.

``x_ht`` is the open parameter. The authors set it from regions an expert has confirmed
as hallucinated, or from imaging theory. This project has no expert annotation, and
setting it from the null-space reasoning ``err_free`` is built on would make the
comparison circular (D108), so nothing here tunes it.
"""

from __future__ import annotations

import numpy as np

#: The authors' values for CT.
CT_PATCH = 64
CT_FRC_THRESHOLD = 0.5
#: 0.33 cycles/mm at a 0.48 mm pixel, as a fraction of Nyquist (1 / (2 x 0.48) cycles/mm).
CT_X_HT_FRACTION_OF_NYQUIST = 0.33 * 2 * 0.48

#: The authors' air rule, as fractions of the image's largest value: a pixel counts when
#: above 200/2686 of it, a patch passes when more than a tenth of its pixels count and
#: its mean is above 150/2686.
AIR_PIXEL_FRACTION = 200.0 / 2686.0
AIR_MEAN_FRACTION = 150.0 / 2686.0
AIR_COUNT_FRACTION = 0.1


def _unit_range(patch: np.ndarray) -> np.ndarray:
    lo, hi = float(patch.min()), float(patch.max())
    if hi <= lo:
        return np.zeros_like(patch, dtype=float)
    return (patch.astype(float) - lo) / (hi - lo)


def _ring_sums(values: np.ndarray, n_rings: int) -> np.ndarray:
    """Ring sums of a centred spectrum, the way the authors' ``spinavej`` forms them."""
    side = values.shape[0]
    centre = side // 2
    yy, xx = np.indices(values.shape)
    d = np.hypot(yy - centre, xx - centre)
    lower, upper = np.floor(d).astype(int), np.ceil(d).astype(int)
    out = np.empty(n_rings, dtype=values.dtype)
    for i in range(n_rings):
        out[i] = (values[lower == i].sum() + values[upper == i].sum()) / 2.0
    return out


def frc_curve(a: np.ndarray, b: np.ndarray, hann: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Fourier ring correlation of two square patches.

    Returns ``(x, frc)`` with ``x`` the ring's frequency as a fraction of Nyquist. A patch
    with no contrast has no spectrum to correlate, and its curve is NaN.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise ValueError(f"two square patches of one size are needed, got {a.shape} and {b.shape}")
    side = a.shape[0]
    a, b = _unit_range(a), _unit_range(b)
    if hann:
        w = np.hanning(side)
        window = np.outer(w, w)
        a, b = a * window, b * window
    fa = np.fft.fftshift(np.fft.fft2(a))
    fb = np.fft.fftshift(np.fft.fft2(b))
    n_rings = side // 2
    cross = np.real(_ring_sums(fa * np.conj(fb), n_rings))
    power = _ring_sums(np.abs(fa) ** 2, n_rings) * _ring_sums(np.abs(fb) ** 2, n_rings)
    with np.errstate(divide="ignore", invalid="ignore"):
        frc = np.abs(cross) / np.sqrt(power)
    x = np.arange(n_rings) / (side / 2.0)
    return x, frc


def cutoff(x: np.ndarray, frc: np.ndarray, threshold: float = CT_FRC_THRESHOLD) -> float:
    """``x_ct``: where the curve first meets the threshold, from the low-frequency side.

    Linear between rings, which is the segment intersection the authors compute. The last
    ring is dropped, as theirs is. Infinite when the curve never meets the threshold, and
    NaN when the curve is not defined.
    """
    x, f = np.asarray(x, dtype=float)[:-1], np.asarray(frc, dtype=float)[:-1]
    if not np.isfinite(f).all():
        return float("nan")
    g = f - threshold
    for i in range(len(g) - 1):
        if g[i] == 0.0:
            return float(x[i])
        if g[i] * g[i + 1] < 0.0:
            return float(x[i] + (x[i + 1] - x[i]) * g[i] / (g[i] - g[i + 1]))
    if g[-1] == 0.0:
        return float(x[-1])
    return float("inf")


def passes_air_rule(reference_patch: np.ndarray, max_value: float) -> bool:
    """The authors' rule for a patch that holds enough tissue to be judged."""
    patch = np.asarray(reference_patch, dtype=float)
    count = int((patch > AIR_PIXEL_FRACTION * max_value).sum())
    return bool(count > int(AIR_COUNT_FRACTION * patch.size)
                and patch.mean() > AIR_MEAN_FRACTION * max_value)


def scan(restored: np.ndarray, reference: np.ndarray, patch: int = CT_PATCH,
         stride: int | None = None, threshold: float = CT_FRC_THRESHOLD,
         hann: bool = True, max_value: float = 1.0) -> list[dict]:
    """``x_ct`` for every patch of an image pair.

    ``stride`` defaults to the patch size, the authors' non-overlapping tiling. Only whole
    patches are taken: the authors zero-fill a partial one at the image edge, and a patch
    that is partly zeros is not the same measurement. One row per patch: its top-left
    corner, ``x_ct`` as a fraction of Nyquist, and whether it passes the air rule.
    """
    restored, reference = np.asarray(restored), np.asarray(reference)
    if restored.shape != reference.shape or restored.ndim != 2:
        raise ValueError(f"two images of one shape are needed, got {restored.shape} "
                         f"and {reference.shape}")
    stride = stride or patch
    rows = []
    for top in range(0, restored.shape[0] - patch + 1, stride):
        for left in range(0, restored.shape[1] - patch + 1, stride):
            sl = (slice(top, top + patch), slice(left, left + patch))
            x, frc = frc_curve(reference[sl], restored[sl], hann=hann)
            rows.append({"top": top, "left": left,
                         "x_ct": cutoff(x, frc, threshold),
                         "tissue": passes_air_rule(reference[sl], max_value)})
    return rows


def marked(x_ct, tissue, x_ht: float) -> np.ndarray:
    """The authors' decision: a tissue patch whose ``x_ct`` is at or below ``x_ht``."""
    x_ct = np.asarray(x_ct, dtype=float)
    return np.asarray(tissue, dtype=bool) & np.isfinite(x_ct) & (x_ct <= x_ht)
