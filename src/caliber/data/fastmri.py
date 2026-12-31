"""fastMRI [28] + fastMRI+ [29] loader — the primary empirical substrate (T2.1).

Why raw measurements matter here: the acquisition operator is the variable
under study, so it must be *chosen*, not inherited. Fully-sampled k-space lets
us synthesise a whole grid of operators retrospectively, which is also what
makes the operator known at both calibration and deployment (Sec. 13).

Pipeline, single-coil, per slice:

    k-space (H, W complex) -> ifft2 -> centre crop -> magnitude -> normalise

Multi-coil volumes are reduced by root-sum-of-squares. That is a deliberate
simplification consistent with the Sec. 17 compute profile; it means the
operator studied is single-coil Cartesian undersampling, which should be stated
in the Experimental Setup rather than left implicit.

Data access is credentialed and has lead time — see Appendix A of
Documentation/T2.1_data_and_operator_pipeline.md. This module reads whatever is
present under ``data/raw/fastmri`` and raises a clear error otherwise, so the
pipeline can be developed against phantoms meanwhile.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import Tensor

from .base import Item, SliceDataset, center_crop, normalise
from .splits import DEFAULT_SALT, SPLITS, split_for


def _require_h5py():
    try:
        import h5py
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise ImportError("fastMRI loading requires h5py") from exc
    return h5py


def find_volumes(root: str | Path) -> list[Path]:
    """All ``.h5`` volumes under ``root``, at any depth, in a stable order.

    The search is recursive because archives rarely unpack flat: fastMRI ships
    ``singlecoil_val.tar.gz`` that expands to a ``singlecoil_val/`` directory,
    Kaggle re-wraps that in another level, and M4Raw's zip nests under
    ``multicoil_val/``. Pointing a config at the directory the user actually
    downloaded, rather than at whichever inner directory happens to hold the
    files, removes a class of "no .h5 volumes found" confusion that costs an
    afternoon each time it happens.
    """
    return sorted(Path(root).rglob("*.h5"))


def load_annotations(csv_path: str | Path) -> dict[str, list[dict]]:
    """Parse fastMRI+ pathology annotations into ``{file_stem: [box, ...]}``.

    fastMRI+ ships bounding boxes per slice with columns
    ``file, slice, study_level, x, y, width, height, label``. Boxes are kept in
    raw pixel coordinates; conversion to the working resolution happens at load
    time so that a change of resolution does not require re-parsing.
    """
    by_file: dict[str, list[dict]] = defaultdict(list)
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("x"):
                continue  # study-level rows carry no box
            try:
                by_file[row["file"]].append(
                    {
                        "slice": int(row["slice"]),
                        "x": int(float(row["x"])),
                        "y": int(float(row["y"])),
                        "width": int(float(row["width"])),
                        "height": int(float(row["height"])),
                        # Several fastMRI+ labels carry trailing whitespace
                        # ("Joint Effusion "), which silently splits a label
                        # into two categories in any per-label breakdown.
                        "label": row.get("label", "").strip(),
                    }
                )
            except (ValueError, KeyError):
                continue
    return dict(by_file)


#: Grid the fastMRI+ boxes are defined on — fastMRI's standard ``reconstruction_esc``
#: reference image, not the raw k-space grid. Used only when a volume ships no
#: reference reconstruction to read the shape from.
ANNOTATION_GRID = (320, 320)


def image_from_kspace(kspace: Tensor, centred: bool = True) -> Tensor:
    """The complex image of fully-sampled k-space, laid out as the scanner lays it out.

    fastMRI and M4Raw store k-space with the zero frequency in the **middle** of the array
    and expect the image's origin in the middle too. ``ifft2`` assumes both sit at index 0.
    Skipping the first shift only puts a sign on alternate pixels, which the magnitude
    hides; skipping the second swaps the image's quadrants, which the magnitude does not
    hide, and the centre crop that follows then keeps the *edges* of the field of view
    (P-47). ``centred=False`` is that bug, kept so that old banks stay re-runnable.
    """
    if not centred:
        return torch.fft.ifft2(kspace, norm="ortho")
    dims = (-2, -1)
    return torch.fft.fftshift(
        torch.fft.ifft2(torch.fft.ifftshift(kspace, dim=dims), norm="ortho"), dim=dims)


def boxes_to_mask(
    boxes: list[dict],
    grid_shape: tuple[int, int],
    out_shape: tuple[int, int],
) -> Tensor:
    """Rasterise bounding boxes on their own grid, then crop to the working resolution.

    ``grid_shape`` is **the grid the annotations were drawn on**, which is not
    the raw k-space grid. fastMRI+ boxes are defined against fastMRI's 320x320
    ``reconstruction_esc`` reference image; knee k-space inverts to 640x368.
    Rasterising on the k-space grid puts every box in the wrong place — and
    wrong in a way nothing downstream can detect, since a misplaced mask is
    still a perfectly valid mask. Measured on the real annotation file, boxes
    span exactly ``x+width <= 319`` and ``y+height <= 320``, which is what
    fixes the grid at 320x320.

    The caller crops the *image* to the same ``grid_shape`` first, so the two
    reach ``out_shape`` through an identical centre crop.
    """
    mask = torch.zeros(*grid_shape, dtype=torch.bool)
    for box in boxes:
        y0 = max(0, box["y"])
        x0 = max(0, box["x"])
        y1 = min(grid_shape[0], y0 + box["height"])
        x1 = min(grid_shape[1], x0 + box["width"])
        if y1 > y0 and x1 > x0:
            mask[y0:y1, x0:x1] = True
    return center_crop(mask.float(), out_shape) > 0.5


class FastMRIDataset(SliceDataset):
    """Single-slice fastMRI reader producing fully-sampled reference images."""

    name = "fastmri"
    modality = "mri"
    anatomy = "knee"

    def __init__(
        self,
        root: str | Path,
        split: str = "calib",
        image_shape: tuple[int, int] = (256, 256),
        slices_per_volume: int = 1,
        annotations_csv: str | Path | None = None,
        normalisation: str = "p99",
        limit_volumes: int | None = None,
        annotation_grid: tuple[int, int] = ANNOTATION_GRID,
        calib_fraction: float = 0.5,
        design_fraction: float = 0.0,
        split_salt: str = DEFAULT_SALT,
        keep_splits: str | Sequence[str] | None = None,
        centred: bool = True,
    ):
        self.root = Path(root)
        # False reproduces the images every MRI bank up to Week 13 was built on, whose
        # quadrants are swapped (P-47). Only those configs set it; nothing new should.
        self.centred = bool(centred)
        # ``split="auto"`` is the D-022 path: the side is decided per *patient*
        # by the split registry, identically in every run and every operator.
        # An explicit "calib"/"test" forces the whole dataset onto one side,
        # which is what the phantom and smoke configs want and what a real
        # score bank must not use.
        self.split = split
        self.auto_split = split == "auto"
        self.calib_fraction = float(calib_fraction)
        # Nonzero only when a run needs patients held out for choices made by looking
        # at scores -- Track 1's weight and threshold selection (D-051). It is taken
        # from the calibration range, so the test side is the same set either way.
        self.design_fraction = float(design_fraction)
        self.split_salt = split_salt
        self._patient_cache: dict[str, str] = {}
        self.image_shape = tuple(image_shape)
        self.slices_per_volume = int(slices_per_volume)
        self.normalisation = normalisation
        self.annotation_grid = tuple(annotation_grid)
        if not self.root.is_dir():
            raise FileNotFoundError(
                f"fastMRI directory not found: {self.root}. See T2.1 Appendix A - "
                "access is credentialed and must be requested before Week 3."
            )
        self.files = find_volumes(self.root)
        if not self.files:
            raise FileNotFoundError(f"no .h5 volumes under {self.root} (searched recursively)")
        # Filtering happens BEFORE limit_volumes, and that order is the whole point.
        # Limiting first and filtering second is what makes a design-split run expensive:
        # the split is a property of the patient, so ~8% of any prefix lands on `design`
        # at design_fraction=0.10 and a 30-volume prefix yields two or three usable
        # volumes out of thirty reconstructions.
        if keep_splits is not None:
            self.files = self._filter_by_split(keep_splits)
        if limit_volumes:
            self.files = self.files[:limit_volumes]
        self.annotations = load_annotations(annotations_csv) if annotations_csv else {}
        self._index = [
            (f, s) for f in self.files for s in range(self.slices_per_volume)
        ]

    def __len__(self) -> int:
        return len(self._index)

    def __getitem__(self, index: int) -> Item:
        h5py = _require_h5py()
        path, slice_offset = self._index[index]
        with h5py.File(path, "r") as fh:
            if "kspace" not in fh:
                # Some redistributions ship only ``reconstruction_*`` images.
                # Those cannot support this project at all: the acquisition
                # operator is the variable under study, so it has to be applied
                # to fully-sampled k-space, not inferred from a finished image.
                raise KeyError(
                    f"{path.name} has no 'kspace' dataset (found: {sorted(fh.keys())}). "
                    "Raw k-space is required - see Appendix A.1 of "
                    "Documentation/T2.1_data_and_operator_pipeline.md."
                )
            kspace = fh["kspace"]
            n_slices = kspace.shape[0]
            # Central slices carry the most anatomy; single-slice 2-D is the
            # compute profile in Sec. 17.
            mid = n_slices // 2
            slice_idx = min(max(0, mid + slice_offset - self.slices_per_volume // 2), n_slices - 1)
            raw = torch.as_tensor(kspace[slice_idx])
            # The reference reconstruction defines the grid the annotations were
            # drawn on. Reading it from the file beats assuming it, because the
            # value differs between fastMRI splits.
            grid_shape = self.annotation_grid
            for key in ("reconstruction_esc", "reconstruction_rss"):
                if key in fh:
                    grid_shape = tuple(fh[key].shape[-2:])
                    break
            # fastMRI carries the de-identified patient hash in the file
            # attributes. It is the only thing that makes a patient-level split
            # possible, and it is *not* the filename: singlecoil_val's 199
            # volumes come from 96 patients (D-027).
            patient = str(fh.attrs.get("patient_id", "")) or path.stem

        coil_images = image_from_kspace(raw, centred=self.centred)
        if coil_images.dim() == 3:  # multi-coil (coils, H, W) -> root sum of squares
            image = coil_images.abs().pow(2).sum(dim=0).sqrt()
        else:
            image = coil_images.abs()

        raw_shape = tuple(image.shape[-2:])
        # Two crops, deliberately. The image lands on the annotation grid first,
        # then both image and mask take the *same* second crop to the working
        # resolution. Cropping the image straight to image_shape would give the
        # same pixels here, but it leaves the two grids agreeing by coincidence
        # rather than by construction — and a misplaced mask has no symptom.
        image = center_crop(image, grid_shape)
        image = normalise(center_crop(image, self.image_shape), self.normalisation)

        annotation = None
        boxes = [
            b for b in self.annotations.get(path.stem, []) if b["slice"] == slice_idx
        ]
        if boxes:
            annotation = boxes_to_mask(boxes, grid_shape, self.image_shape)

        self._patient_cache[path.stem] = patient
        split = (
            split_for(
                patient,
                calib_fraction=self.calib_fraction,
                design_fraction=self.design_fraction,
                salt=self.split_salt,
            )
            if self.auto_split
            else self.split
        )

        return Item(
            dataset=self.name,
            split=split,
            sample_id=path.stem,
            slice_idx=int(slice_idx),
            image=image.to(torch.float32),
            annotation=annotation,
            meta={"source": str(path), "raw_shape": raw_shape, "patient_id": patient},
        )

    def _filter_by_split(self, keep_splits: str | Sequence[str]) -> list[Path]:
        """Keep only the volumes whose patient lands on one of ``keep_splits``.

        **Why this exists.** The loader has always *labelled* each item with its split
        while processing every volume it finds. For calibration and test that is right —
        both sides are wanted and the labels sort them afterwards. For the design side it
        is ruinous: `design_fraction=0.10` puts 8 of 96 patients on `design` (D-054), so a
        run that reconstructs the whole dataset spends ~92% of its GPU-equivalent time on
        rows the weight selection will discard. Measured against T2.3's 288 s per
        item-operator, that is **47.8 h against 1.9 h** for the same 8 patients.

        **It changes no patient's assignment.** The split is a pure function of the patient
        key, the fraction and the salt (D-022, D-027); this chooses which patients are
        *processed*, never which side they are on. A volume kept under a filter carries the
        same label it would have carried without one, which `tests/test_split_filter.py`
        asserts rather than assumes.

        **Cost:** one h5 attribute read per volume, to recover the patient id. Milliseconds
        against minutes of reconstruction, but it does touch every file once at
        construction, so a dataset on cold network storage will pause here.
        """
        if not self.auto_split:
            raise ValueError(
                f"keep_splits={keep_splits!r} needs split='auto'. With an explicit "
                f"split={self.split!r} every item is forced onto that side, so filtering "
                "by the computed split would silently keep or drop everything."
            )
        wanted = {keep_splits} if isinstance(keep_splits, str) else set(keep_splits)
        unknown = wanted - set(SPLITS)
        if unknown:
            raise ValueError(
                f"unknown split(s) {sorted(unknown)}; the sides are {list(SPLITS)}"
            )

        h5py = _require_h5py()
        kept, counts = [], dict.fromkeys(SPLITS, 0)
        for path in self.files:
            with h5py.File(path, "r") as fh:
                patient = str(fh.attrs.get("patient_id", "")) or path.stem
            self._patient_cache[path.stem] = patient
            side = split_for(
                patient,
                calib_fraction=self.calib_fraction,
                design_fraction=self.design_fraction,
                salt=self.split_salt,
            )
            counts[side] = counts.get(side, 0) + 1
            if side in wanted:
                kept.append(path)

        if not kept:
            raise FileNotFoundError(
                f"no volume lands on {sorted(wanted)} -- the {len(self.files)} volumes "
                f"under {self.root} split as {counts}. At design_fraction="
                f"{self.design_fraction:g} the design side is empty by construction if the "
                "fraction is 0."
            )
        return kept

    def patient_index(self) -> dict[str, str]:
        """``{sample_id: patient_id}`` for every volume, by reading the attrs.

        Opens each file, so call it once before producing a bank rather than
        per item. This is what :func:`caliber.data.splits.split_summary` and
        :func:`~caliber.data.splits.verify_no_patient_straddles` consume.
        """
        h5py = _require_h5py()
        index = {}
        for path in self.files:
            with h5py.File(path, "r") as fh:
                index[path.stem] = str(fh.attrs.get("patient_id", "")) or path.stem
        return index


class M4RawDataset(FastMRIDataset):
    """Open low-field brain k-space — the development stopgap of D-015.

    M4Raw ships ISMRMRD-converted ``.h5`` with the same ``kspace`` layout
    fastMRI uses, so the reader is inherited unchanged; that compatibility is
    the entire reason it was chosen. Retrospective undersampling needs only
    fully-sampled k-space, which M4Raw has.

    It is a *separate class* rather than a ``root`` pointed at different files
    for two reasons, both of which matter more than the code they cost:

    * ``dataset`` is a score-bank column, so M4Raw rows are distinguishable
      from fastMRI rows forever, in any bank, by anyone — not only by whoever
      remembers which config was run.
    * ``reportable = False``. M4Raw is 0.3 T brain against fastMRI's 3 T knee
      and carries **no pathology annotations**, so it cannot close the
      annotation-linked evaluation (Sec. 14). It carries pipeline development,
      solver wiring, and the coverage-curve machinery — nothing that is
      written up.

      **Scoped by D82 (Week 12).** The harm named above is annotation-linked, and
      coverage under operator shift consumes no annotations. So M4Raw carries
      *coverage* claims and not detection claims: ``reportable_claims`` says so,
      and ``reportable`` stays ``False`` because the unqualified claim is still
      not available (``caliber.reportability``).

    Volumes are multi-channel and reduced by root-sum-of-squares, consistent
    with D-008.
    """

    name = "m4raw"
    modality = "mri"
    anatomy = "brain"
    # D82 scopes D-015 rather than reversing it. The flag stays False: the unqualified
    # claim is still not available. What M4Raw carries is coverage under operator shift,
    # which consumes no annotations; a detection number from it stays a development value.
    reportable = False
    reportable_claims = frozenset({"coverage"})
