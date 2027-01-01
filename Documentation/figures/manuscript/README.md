# Manuscript figures — received, audited, NOT yet the paper's figures

**Received** from Track 2 with T2.13 (week 14), copied here unmodified from
`T2.13_for_angshuman/figures/`. **Audited 1 January 2027 (D124). None of the five is
currently usable in `T1.7_preprint_draft.md`**, for reasons that are the paper's rather
than Track 2's: they were drawn correctly, from the banks they name, before the P-48
ruling existed.

Do not wire any of these into the manuscript without reading this file first.

## What each one is

| file | bank it is drawn from | why it cannot go in yet |
|---|---|---|
| `fig1_coverage_by_operator` | fastMRI knee, **face prior** | that bank carries **no claims** (D80/D82: the prior is not admissible for MRI). The paper's MRI bank is M4Raw + BraTS |
| `fig2_gap_vs_signed_distance` | fastMRI knee, face prior | same bank, **and** it plots gap-versus-signed-distance — the claim §6.3 **withdrew as refuted** (D101, D102, D106) |
| `fig3_coverage_vs_flag_area` | fastMRI knee, face prior | same bank |
| `fig4_ct_coverage_by_operator` | **stamped LIDC CT bank** (TotalSegmentator substrate, 51 test subjects) | right bank, wrong score: drawn at **equal thirds**, so its right-hand panel shows naive coverage at 1.000 almost everywhere — the exact P-48 artefact (1.000 with the residual, 0.374 without) |
| `fig5_gap_vs_distance_two_modalities` | fastMRI knee + face-prior CT | both panels plot the **withdrawn** distance-ordering claim; the CT panel shows the rising trend that is **refuted** on the stamped bank |

## How the audit was done

Figure 1 was identified by its missing cells, not by its title. `scripts/make_figures.py`
titles MRI panels `"fastMRI knee, 44 test patients"` **by default**, so a title is not
evidence of a bank — the module's own comment at l. 68 warns about exactly this. The
discriminating fact: on M4Raw, `equispaced1d R2` has no positive regions and is blank
while `variable_density2d R2` is 0.000; Figure 1 plots `equispaced1d R2` and leaves
`variable_density2d R2` blank, which is the opposite pattern. Figure 4 was identified by
its right-hand panel reproducing T2.13 §6b's 1.000-at-sparse-view-180 reading.

## What has to happen before they can be used

Two separate problems, and the second is not about weights.

1. **Wrong bank (figures 1, 2, 3, 5).** The MRI figures must be redrawn on the stamped
   M4Raw + BraTS bank, passing `--mri-label` so they do not go out titled `fastMRI knee`.
   Figures 2 and 5 should not be redrawn at all unless §6.3 is rewritten — the claim they
   illustrate is withdrawn.
2. **Wrong table (figures 1, 3, 4).** All three are built from `coverage_by_patient.py`,
   which **re-estimates its scales on each calibrating operator**. That is the path T2.13
   §6b showed turning over (1.000 against 0.374), and the manuscript quotes the 72-pair
   table instead, which freezes its scales at one operator. Regenerating at D42's weights
   fixes the artefact; drawing from `pair_coverage_by_split.py` removes the mechanism.
   Track 1's recommendation is the second, so the figures show the numbers §6.1 quotes.

Tracked as open ask **A9** in `T1.5_cross_track_integration.md`. CPU-only: the banks are
on disk and no GPU pass is involved.
