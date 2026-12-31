# Reproducing Track 2's Numbers

**Owner:** Track 2 · **Started:** Week 12 (T2.11) · **Status:** first cut. It covers the two medical-prior banks the paper rests on (D-070) and the protocol replication. The LIDC bank's control failed as written and Track 1's D86 rules the bank read on its 13-split table (T2.11 §1e to §1g); the CT numbers below are quoted on that basis.

This is the path from a clean clone to the numbers Track 2 reports. Every command here has been run on the project machine and is recorded, with its output, in the weekly record named beside it. Nothing below ships data or weights: the repository carries code, configs and tests, and each of the rest is fetched from its owner (T2.11 §5).

---

## 1. What you need that the repository does not give you

| | Where it comes from | Terms | Lands in |
|---|---|---|---|
| M4Raw brain k-space, validation split (240 volumes, 30 subjects) | Zenodo 8056074 | CC BY 4.0 | `data/raw/m4raw/multicoil_val/` |
| TotalSegmentator CT v2.0.1 (100 of 1,228 subjects used) | Zenodo 10047292 | CC BY 4.0 | `data/raw/totalsegmentator/<subject>/` |
| fastMRI knee `singlecoil_val` (199 volumes) | NYU, by application | no redistribution | `data/raw/fastmri/singlecoil_val/` |
| Song et al.'s BraTS and LIDC score models | the authors' Google Drive, linked from `yang-song/score_inverse_problems` | none stated | `checkpoints/song_inverse_problems/` |
| `ddpm-celebahq-256` (development banks only) | Hugging Face | Apache-2.0 | `checkpoints/ddpm-celebahq-256/` |

`python scripts/fetch_data.py --list` prints the full table with sizes and what is manual. T2.1 Appendix A has the provenance and the verification of each archive.

The medical-prior results need M4Raw, TotalSegmentator and the two score models. fastMRI and the face prior are needed only for the development banks and for the fastMRI row of the protocol replication.

---

## 2. Environment

```bash
pip install -e ".[dev,solvers,convert,figures]"
python -m pytest -q          # 1,287 passed, 14 skipped at T2.13
```

The banks were built on one laptop GPU (RTX 3050, 6 GB) with `torch 2.13.0+cu126`. Every analysis runs on the CPU from a finished bank (score-bank rule 1). Two things from the problem log save time on Windows:

- Set `OPENBLAS_NUM_THREADS=1` for the analysis scripts (P-38).
- A long run needs free *system* commit memory, not GPU memory (P-38, P-41). Do not read a bank's checkpoint files while its runner is writing them (P-39).

---

## 3. The priors

```bash
# download checkpoint_26 (BraTS) and checkpoint_101 (LIDC) from the authors' Drive into
#   checkpoints/song_inverse_problems/brats_ncsnpp_ve/  and  .../ct2d_320_ncsnpp_ve/
python scripts/convert_song_checkpoint.py \
    checkpoints/song_inverse_problems/brats_ncsnpp_ve/checkpoint_26 \
    --out checkpoints/song_inverse_problems/brats_ncsnpp_ve/ncsnpp_brats240.pt
python scripts/convert_song_checkpoint.py \
    checkpoints/song_inverse_problems/ct2d_320_ncsnpp_ve/checkpoint_101 \
    --config lidc320 --out checkpoints/song_inverse_problems/ct2d_320_ncsnpp_ve/ncsnpp_lidc320.pt
python -m pytest -q tests/test_ncsnpp.py
```

The converter refuses a checkpoint with a layer it cannot place. `tests/test_ncsnpp.py` checks the port against values recorded from Song et al.'s own Flax model (agreement ≈ 1×10⁻⁵ of the score's magnitude, T2.10 §2 and §8).

---

## 4. The banks

A bank is a function of its config (D-041): the same config gives the same draws in any process, and the run directory is named by the config's hash. If your hash matches, you built the same bank.

| Bank | Config | Run id | Pairs | GPU time |
|---|---|---|---|---|
| MRI, M4Raw + BraTS prior | `w14_m4raw_brats_gpu.yaml` | `w14_m4raw_brats_gpu-e7371776be091a7e` | 2,160 | 2.6 h |
| CT, TotalSegmentator + LIDC prior | `w12_ct_lidc_gpu.yaml` | `w12_ct_lidc_gpu-e2d9d249aab63e6b` | 900 | ≈ 21 h |

```bash
python -u -m caliber.runner configs/experiments/w14_m4raw_brats_gpu.yaml
python -u -m caliber.runner configs/experiments/w12_ct_lidc_gpu.yaml
```

The Week 11 M4Raw bank (`w11_m4raw_brats_gpu-2643c9bfa71f4793`) and every earlier MRI bank were built on images with their quadrants exchanged (P-47, T2.13 §1). They are kept as records and are not quoted.

Both checkpoint every 10 pairs and resume from the checkpoint when the same command is run again (D-042). `--dry-run` builds the operators, runs their health check and prints the run id without touching the GPU.

Each manifest records what the bank may be quoted for. Both of these carry **coverage claims and not detection claims** (D80, D82, D-072):

```bash
python scripts/restamp_bank.py runs/<run_id>     # prints the claims; --write applies them
```

---

## 5. The numbers

`M` is the MRI bank with patient ids, `C` the CT bank. One subject is one patient on CT, so it clusters on `sample_id`.

```bash
export OPENBLAS_NUM_THREADS=1
python scripts/add_patient_ids.py runs/w14_m4raw_brats_gpu-e7371776be091a7e --data-root data/raw/m4raw/multicoil_val
M=runs/w14_m4raw_brats_gpu-e7371776be091a7e_by_patient
C=runs/w12_ct_lidc_gpu-e2d9d249aab63e6b
MLOW=mri.random1d.R2.c0.08.s0;  MHIGH=mri.random1d.R8.c0.08.s0
CLOW=ct.sparse_view.v180.a180.dfull;  CHIGH=ct.sparse_view.v30.a180.dfull
```

### MRI, medical prior (T2.13 §2a; T2.10 §6 records the superseded bank)

| Number | Value | Command |
|---|---|---|
| Naive coverage, 1-D R2 → `variable_density2d` R2 / R4 / R8 | 0.000 / 0.008 / 0.123 | `coverage_by_patient.py $M --low $MLOW --high $MHIGH --transfer` |
| Naive coverage, 1-D R8 → the same three | 0.000 / 0.217 / 0.584 | same |
| Group-conditional, across-split mean, R4 / R8 (2-D R2 has too few positives) | 0.893 / 0.895 | `split_noise_floor.py`, next row |
| Below nominal on every one of 13 patient splits | 13 of 13 | `split_noise_floor.py $M --low $MLOW --high $MHIGH` |
| cos θ, median over operators | +0.695 | `label_comparison.py $M --calibration-operator $MLOW` |

Thirty patients resampled 13 ways is a robustness check against the choice of split. It is not 13 replications (D82).

### CT, medical prior (T2.11 §1g to §1i)

Run in this order. The first command is the pre-registered control (T2.11 §1c): if its group-conditional arm does not sit at nominal, stop. On the bank as built the control misses on the registry split (0.831) and holds over 13 patient splits (0.897); Track 1's D86 rules the bank read on that table (T2.11 §1e to §1g). Every number from it is reported on the registry split with the both-sides interval and beside the across-split mean: `pair_coverage_by_split.py $C --cluster sample_id --out-dir <dir>`.

| Step | Command |
|---|---|
| 1. Matched-operator control, alone (add `--transfer` only once it has passed) | `coverage_by_patient.py $C --cluster sample_id --low $CLOW --high $CHIGH` |
| 2. cos θ, before any score result is read (T2-C) | `label_comparison.py $C --calibration-operator $CLOW` |
| 3. Patient-split noise floor | `split_noise_floor.py $C --cluster sample_id --low $CLOW --high $CHIGH` |
| 4. Operator distances, all pairs | `ct_distances.py $C --all-pairs --measures null_space_growth null_space_projection --out <csv>` |
| 5. Track 1's safety rule on the pair tables (T2.11 §1h) | `t1a_safety_rule.py $C --distances <csv> --pair-coverage-dir <dir> --out <t1a dir>` |
| 6. Track 1's gap prediction on the same tables (T2.11 §1i) | `t1b_gap_prediction.py <dir> --distances <csv> --manifest $C/manifest.json --out <t1b dir>` |

| Number | Value |
|---|---|
| Matched arm, across 13 patient splits | 0.892 to 0.905 |
| Naive transfer below nominal, across-split mean | 36 of 72 ordered pairs; worst 0.377 |
| Sign rule, false-safe rate against the trivial rule | 0.361 against 0.319 |
| Gap prediction, cells where the distance beats every baseline | 0 of 4 |
| Spread of a transfer cell against the density ratio at the threshold (D92), 72 pairs | ρ +0.977, median measured / predicted 0.97 |

The last row is `transfer_spread_ratio.py $C --cluster sample_id --pair-dir <dir> --out <csv>` (T2.11 §1j). Since D89 the safety rule's gate is family-wise, and step 5 passes it without an override.

### The protocol replication (T2.11 §3)

| Bank | Scale-only control against the posterior spread, AUROC | Command |
|---|---|---|
| fastMRI, face prior (rebuilt, `w14_fastmri_face_gpu.yaml`) | 0.921 against 0.859 (full-image spread); above at 9 of 9 operators | `protocol_replication.py <fastmri bank>_by_patient --dispersion <dispersion.parquet>` |
| TotalSegmentator, face prior | 0.997 against 0.994; above at 9 of 9 | `protocol_replication.py <ct bank> --cluster sample_id` |
| M4Raw, BraTS prior | 0.911 against 0.927 (full-image spread); below at 6 of 9, above at 3 | `protocol_replication.py $M --dispersion <dispersion.parquet>` |

---

## 6. What this does not reproduce

- **Anything that needs fastMRI** without your own NYU approval.
- **Bit-identical banks on other hardware.** D-041 makes the draws a function of the config. It does not make floating-point reductions identical across GPUs, so expect agreement to the tolerance `dispersion_baseline.py` checks (1×10⁻² relative on `s_disagree`), not equality.
- **The CT bank, from its own seeds, on the same hardware — and the tolerance above is the wrong shape** (P-46, 4 Dec 2026). Re-running the solver from the stored seeds reproduces **72 of 180** CT pairs under Track 2's own reproduction rule, and **none at la120 or la90**. The central behaviour matches the claim — the median region is within 1% in **168 of 180** pairs — but **the 99th percentile is off by as much as 43%**, so a single relative tolerance describes the middle of the distribution and not its tail. **Traced, D120:** the adjoint is an autograd VJP through `grid_sample` (whose CUDA backward PyTorch's own `use_deterministic_algorithms` docstring lists as non-deterministic) and it runs at *every* CG iteration via `_AtA`; the CG recurrence on a rank-deficient `A^T A` then amplifies a 1e-7 relative perturbation to **52% of the residual by iteration seven**, so a different iterate wins the best-iterate selection. **The CPU adjoint is deterministic, so running the adjoint on CPU reproduces** — at a speed cost. Two things that will *not* help, both measured: a relative improvement margin on the best-iterate test (byte-identical results), and assuming the most ill-posed operators are the least stable (la90 is the *most* stable of five tested; why la120/la90 fail completely is still untraced).
  **What this does and does not affect.** The stored banks are unchanged and every number reported from them stands; they are internally consistent and are what the paper quotes. What does not hold is the stronger claim a reader might take from this page — that running the config returns the bank. **It does not, in the tail.** Treat quantities computed from an upper tail as the ones to re-check first: a conformal threshold at nominal 0.90 coverage *is* an upper quantile, so a threshold recomputed from a regenerated CT bank need not match the stored one even where the medians agree.
- **The development banks' history.** The face-prior banks (T2.3 to T2.9) are not reportable and are not listed here; each weekly record has its own appendix.
- **Track 1's and Track 3's analyses.** They read these banks. Their commands live in their own records.
