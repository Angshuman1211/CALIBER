"""The pieces of T2.13's re-analyses that could be wrong without a symptom."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _script(name):
    path = Path(__file__).resolve().parents[1] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def fg():
    return _script("region_foreground")


@pytest.fixture(scope="module")
def protocol():
    return _script("protocol_replication")


@pytest.fixture(scope="module")
def budget():
    return _script("draw_budget_bank")


def _body(shape=(128, 128)):
    yy, xx = np.indices(shape)
    disc = np.hypot(yy - 64, xx - 60) < 40
    rng = np.random.default_rng(0)
    image = 0.02 * rng.random(shape) + 0.5 * disc
    image[55:70, 45:60] = 0.0                    # an air pocket inside the body
    image[115:120, 20:110] = 0.6                 # a scanner table, not attached
    return image, disc


def test_the_noise_rule_keeps_dark_bone_that_a_two_class_threshold_drops(fg):
    rng = np.random.default_rng(0)
    full = 0.05 * (1 + 0.3 * rng.standard_normal((256, 256)))       # air
    full[:, 70:190] = 0.12                                          # dark bone, 2.4x noise
    full[120:136, 70:190] = 1.0                                     # bright joint fluid
    body = np.zeros((256, 256), dtype=bool)
    body[:, 70:190] = True
    crop = (slice(64, 192), slice(64, 192))
    kept = fg.above_noise(full, (128, 128))
    assert kept.shape == (128, 128)
    assert (kept == body[crop]).mean() > 0.95
    assert (fg.foreground(full[crop]) & body[crop]).sum() < 0.5 * body[crop].sum()


def test_the_mask_is_the_body_with_its_holes_and_without_the_table(fg):
    image, disc = _body()
    mask = fg.foreground(image)
    assert (mask & disc).sum() / disc.sum() > 0.98
    assert mask[60, 50]                          # the pocket is anatomy
    assert not mask[117, 50]                     # the table is not
    assert (mask & ~disc).sum() / disc.sum() < 0.06


def test_an_empty_slice_has_no_object_and_erosion_keeps_a_cut_body(fg):
    assert not fg.foreground(np.zeros((32, 32))).any()
    full = np.ones((32, 32), dtype=bool)
    assert fg.interior(full, 5).all()            # the field of view is not a skin line


def _rows():
    return pd.DataFrame({"sample_id": "a", "slice_idx": 1, "region_id": np.arange(4),
                         "err_total": [1.0, 2.0, 3.0, 4.0], "ann_coverage": [0, 0.4, 0.5, 1]})


def test_restricting_keeps_the_asked_rows_and_refuses_a_partial_mask(protocol, tmp_path):
    df = _rows()
    assert list(protocol.keep_inside(df, "ann_coverage", 0.5, None)["region_id"]) == [2, 3]
    path = tmp_path / "fg.parquet"
    mask = df[["sample_id", "slice_idx", "region_id"]].assign(fg_coverage=[1.0, 0, 0, 1.0])
    mask.to_parquet(path)
    assert list(protocol.keep_inside(df, "fg_coverage", 0.5, str(path))["region_id"]) == [0, 3]
    mask.iloc[:3].to_parquet(path)
    with pytest.raises(ValueError, match="1 of 4"):
        protocol.keep_inside(df, "fg_coverage", 0.5, str(path))


def test_a_fixed_label_threshold_is_not_revalued_on_the_kept_rows(protocol):
    group = pd.DataFrame({"err_total": np.arange(20.0), "s": np.arange(20.0)[::-1]})
    group.loc[19, "s"] = 100.0                   # only the worst region is ranked right
    own = protocol.protocol_row(group, ["s"])
    fixed = protocol.protocol_row(group, ["s"], {0.90: 19.0, 0.75: 19.0})
    assert fixed["auroc90_s"] == pytest.approx(1.0)
    assert own["auroc90_s"] < 0.6


def test_trials_share_no_draws(budget):
    for n in budget.BUDGETS:
        used = [i for b in budget.blocks(32, n) for i in range(b.start, b.stop)]
        assert len(used) == len(set(used)) and max(used) < 32
    assert len(budget.blocks(32, 16)) == 2


def test_more_draws_agree_better_with_the_reference(budget):
    rng = np.random.default_rng(1)
    truth = rng.lognormal(0, 1, 200)
    frames = [pd.DataFrame({"score": truth}).assign(budget=64, trial=0, role="reference")]
    for k in range(2):
        frames.append(pd.DataFrame({"score": truth * rng.lognormal(0, 0.05, 200)})
                      .assign(budget=32, trial=k, role="half"))
    for n in (2, 16):
        for k in range(2):
            noise = rng.lognormal(0, 1 / np.sqrt(n), 200)
            frames.append(pd.DataFrame({"score": truth * noise})
                          .assign(budget=n, trial=k, role="budget"))
    pair = pd.concat(frames)
    pair["region_id"] = pair.index
    rows, reliability = budget.correlations(pair, "score")
    means = rows.groupby("budget")["rho"].mean()
    assert means[16] > means[2]
    assert 0.98 < reliability <= 1.0


def test_the_d42_score_leaves_the_residual_out(budget):
    free, disagree = np.arange(1.0, 9.0), np.arange(8.0, 0.0, -1.0)
    pair = pd.DataFrame({"s_free": free, "s_disagree": disagree, "score": np.nan,
                         "role": "reference"})
    got = budget.with_d42_score(pair)["score_d42"]
    scale = np.quantile(free, 0.75)
    assert np.allclose(got, (free + disagree) / (2 * scale))
