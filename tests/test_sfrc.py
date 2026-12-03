"""sFRC (Kc et al., arXiv 2603.04673), as `caliber.evaluation.sfrc` implements it.

These pin the behaviour the comparison with `err_free` depends on: the curve is 1 for
identical patches and near 0 for unrelated ones, the cutoff moves with the frequency at
which two patches stop agreeing, and the decision rule is the authors'.
"""

from __future__ import annotations

import numpy as np
import pytest

from caliber.evaluation import sfrc


def _lowpass(img: np.ndarray, fraction_of_nyquist: float) -> np.ndarray:
    f = np.fft.fftshift(np.fft.fft2(img))
    side = img.shape[0]
    yy, xx = np.indices(img.shape)
    d = np.hypot(yy - side // 2, xx - side // 2) / (side / 2.0)
    return np.real(np.fft.ifft2(np.fft.ifftshift(f * (d <= fraction_of_nyquist))))


def _texture(seed: int, side: int = 64) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((side, side))


def test_identical_patches_never_meet_the_threshold():
    a = _texture(0)
    x, frc = sfrc.frc_curve(a, a)
    assert len(x) == 32 and x[0] == 0.0 and x[-1] < 1.0
    assert np.allclose(frc, 1.0)
    assert sfrc.cutoff(x, frc) == float("inf")


def test_unrelated_patches_meet_it_at_low_frequency():
    x, frc = sfrc.frc_curve(_texture(1), _texture(2))
    assert np.median(frc[2:]) < 0.3
    assert sfrc.cutoff(x, frc) < 0.2


def test_the_curve_is_invariant_to_an_affine_change_of_intensity():
    a, b = _texture(3), _texture(3) + 0.5 * _texture(4)
    _, f1 = sfrc.frc_curve(a, b)
    _, f2 = sfrc.frc_curve(3.0 * a + 7.0, 0.2 * b - 1.0)
    assert np.allclose(f1, f2, atol=1e-9)


@pytest.mark.parametrize("hann", [True, False])
def test_the_cutoff_follows_the_frequency_where_agreement_ends(hann):
    """Truth plus an invention above a cut frequency: the two agree below it only."""
    truth, invention = _texture(5), _texture(6)
    cuts = (0.25, 0.45, 0.65)
    found = []
    for cut in cuts:
        restored = _lowpass(truth, cut) + (invention - _lowpass(invention, cut))
        x, frc = sfrc.frc_curve(truth, restored, hann=hann)
        found.append(sfrc.cutoff(x, frc))
    assert found[0] < found[1] < found[2]
    assert all(abs(f - c) < 0.12 for f, c in zip(found, cuts, strict=True))


def test_cutoff_interpolates_between_rings_and_drops_the_last():
    x = np.array([0.0, 0.25, 0.5, 0.75])
    assert sfrc.cutoff(x, np.array([1.0, 0.7, 0.3, 0.0])) == pytest.approx(0.375)
    # the only crossing is into the last ring, which is not read
    assert sfrc.cutoff(x, np.array([1.0, 0.9, 0.8, 0.0])) == float("inf")
    assert np.isnan(sfrc.cutoff(x, np.array([1.0, np.nan, 0.3, 0.0])))


def test_a_patch_without_contrast_has_no_curve():
    x, frc = sfrc.frc_curve(np.zeros((64, 64)), _texture(7))
    assert np.isnan(sfrc.cutoff(x, frc))


def test_air_rule():
    assert not sfrc.passes_air_rule(np.zeros((64, 64)), 1.0)
    assert sfrc.passes_air_rule(np.full((64, 64), 0.3), 1.0)
    sliver = np.zeros((64, 64))
    sliver[:4] = 0.9                      # under a tenth of the pixels
    assert not sfrc.passes_air_rule(sliver, 1.0)


def test_scan_tiles_the_image_and_marks_by_the_authors_rule():
    rng = np.random.default_rng(8)
    reference = rng.random((320, 320)) * 0.5 + 0.25
    restored = reference.copy()
    restored[64:128, 128:192] = rng.random((64, 64)) * 0.5 + 0.25     # one invented tile
    rows = sfrc.scan(restored, reference)
    assert len(rows) == 25
    x_ct = np.array([r["x_ct"] for r in rows])
    tissue = np.array([r["tissue"] for r in rows])
    flags = sfrc.marked(x_ct, tissue, sfrc.CT_X_HT_FRACTION_OF_NYQUIST)
    assert flags.sum() == 1
    hit = rows[int(np.flatnonzero(flags)[0])]
    assert (hit["top"], hit["left"]) == (64, 128)
    # an air patch is never marked, whatever its cutoff
    assert not sfrc.marked(np.array([0.0]), np.array([False]), 0.5)[0]
    # overlapping scan on the region lattice
    assert len(sfrc.scan(restored, reference, stride=16)) == 17 * 17


def test_the_ct_threshold_is_the_authors_value_in_nyquist_units():
    assert pytest.approx(0.3168, abs=1e-4) == sfrc.CT_X_HT_FRACTION_OF_NYQUIST
