"""Per-survey ML recipes: HST, JWST, Euclid, Rubin, Legacy Survey, SDSS, DESI.

Each recipe writes a few small synthetic files laid out like that archive's
products (the same HDU names, EXTVER, companion planes and DQ conventions; no
network), builds the dataset that assembles science, uncertainty and quality
planes into one payload, runs a warm loader epoch, applies a batched
augmentation + normalization pipeline to every batch, checks the result and
prints the measured loader throughput.

Run: ``pixi run python examples/example_ml_survey_recipes.py``
(``TORCHFITS_EXAMPLE_FAST=1`` uses fewer samples).
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import ConcatDataset

import torchfits
from torchfits.data import (
    Band,
    Ext,
    FitsMultiBandDataset,
    FitsSpectrumDataset,
    make_loader,
)
from torchfits.hdu import HDUList, TensorHDU
from torchfits.transforms import (
    Compose,
    IvarNoise,
    RandomCrop,
    RandomCutout,
    RandomDihedral,
    RandomFlip,
    Rebin,
    RobustNormalize,
)

FAST = os.environ.get("TORCHFITS_EXAMPLE_FAST") == "1"
N = 8 if FAST else 32  # samples per survey
SIZE = 64  # cutout side
BATCH = 8
GEN = torch.Generator().manual_seed(0)


def _check(ok: bool, what: str) -> None:
    if not ok:
        raise RuntimeError(f"check failed: {what}")


def _sky(*shape: int, level: float = 100.0, sigma: float = 5.0) -> torch.Tensor:
    return level + sigma * torch.randn(*shape, generator=GEN)


def _flags(shape: tuple[int, ...], bits: list[int], dtype: torch.dtype) -> torch.Tensor:
    """A DQ plane with a few pixels flagged on each of *bits*."""
    dq = torch.zeros(shape, dtype=dtype)
    flat = dq.view(-1)
    for bit in bits:
        idx = torch.randint(0, flat.numel(), (4,), generator=GEN)
        flat[idx] |= 1 << bit
    return dq


def _write(path: Path, hdus: list[TensorHDU]) -> str:
    HDUList([TensorHDU(torch.empty(0)), *hdus]).write(str(path), overwrite=True)
    return str(path)


def _epoch(
    ds: Any, step: Callable[[Any], Any], *, pad: bool = False
) -> tuple[Any, Any, float]:
    """A warm-up epoch, then a timed one (loading + *step* on every batch).

    Returns the last batch as loaded, the same batch after *step*, and the
    samples per second of the timed epoch.
    """
    loader = make_loader(ds, batch_size=BATCH, shuffle=False, num_workers=0, pad=pad)
    for batch in loader:  # warm the page cache, read plans and lazy imports
        step(batch)
    n, batch, out = 0, None, None
    start = time.perf_counter()
    for batch in loader:
        out = step(batch)
        n += out["flux"].shape[0]
    return batch, out, n / (time.perf_counter() - start)


def _report(name: str, out: dict[str, Any], rate: float) -> None:
    shapes = ", ".join(
        f"{k}{tuple(v.shape)}" for k, v in out.items() if torch.is_tensor(v)
    )
    print(f"{name:<15} {rate:9,.0f} samples/s   {shapes}")


# -- HST: _flt.fits, SCI/ERR/DQ per chip, chips told apart by EXTVER -----------


def hst(root: Path) -> None:
    files = []
    for i in range(N // 2):
        hdus = []
        for chip in (1, 2):
            hdus += [
                TensorHDU(_sky(SIZE, SIZE), {"EXTNAME": "SCI", "EXTVER": chip}),
                TensorHDU(
                    torch.full((SIZE, SIZE), 5.0), {"EXTNAME": "ERR", "EXTVER": chip}
                ),
                # 4 = bad detector pixel, 16 = hot pixel, 256 = saturated
                TensorHDU(
                    _flags((SIZE, SIZE), [2, 4, 8], torch.int16),
                    {"EXTNAME": "DQ", "EXTVER": chip},
                ),
            ]
        files.append(_write(root / f"hst_{i}_flt.fits", hdus))
    # Each chip is its own sample: one dataset per EXTVER, concatenated.
    ds = ConcatDataset(
        [
            FitsMultiBandDataset(
                files,
                [
                    Band(
                        "F814W",
                        sci=("SCI", v),
                        sigma=("ERR", v),
                        dq=("DQ", v),
                        bad_bits=[2, 4, 8],
                    )
                ],
                keep_dq=True,
            )
            for v in (1, 2)
        ]
    )
    pipeline = Compose([RandomDihedral(), RandomCutout(8, fill=0.0), RobustNormalize()])
    raw, out, rate = _epoch(ds, pipeline)
    _check(len(ds) == N, "one sample per chip")
    _check(
        torch.allclose(raw["ivar"], torch.full_like(raw["ivar"], 1 / 25)),
        "ivar = 1 / ERR**2",
    )
    _check(torch.equal(raw["mask"], raw["dq"] == 0), "every flagged pixel is masked")
    _check(
        int((out["dq"] != 0).sum()) == int((raw["dq"] != 0).sum()),
        "dq flags move, none lost",
    )
    _report("HST (flt)", out, rate)


# -- JWST: _cal.fits, SCI/ERR/DQ (uint32, bit 0 DO_NOT_USE), one file per filter -


def jwst(root: Path) -> None:
    filters = ("F115W", "F200W", "F444W")
    samples = []
    for i in range(N):
        sample = {}
        for f in filters:
            sample[f] = _write(
                root / f"jw_{i}_{f.lower()}_cal.fits",
                [
                    TensorHDU(
                        _sky(SIZE, SIZE, level=1.0, sigma=0.05), {"EXTNAME": "SCI"}
                    ),
                    TensorHDU(torch.full((SIZE, SIZE), 0.05), {"EXTNAME": "ERR"}),
                    TensorHDU(
                        _flags((SIZE, SIZE), [0, 2], torch.int32), {"EXTNAME": "DQ"}
                    ),
                    TensorHDU(torch.ones(SIZE, SIZE), {"EXTNAME": "AREA"}),
                ],
            )
        samples.append(sample)
    bands = [
        Band(f, sci="SCI", sigma="ERR", dq="DQ", file=f, bad_bits=[0]) for f in filters
    ]
    ds = FitsMultiBandDataset(samples, bands)
    pipeline = Compose(
        [RandomCrop(48), RandomFlip(), IvarNoise(0.3), RobustNormalize()]
    )
    raw, out, rate = _epoch(ds, pipeline)
    _check(not bool(raw["mask"].all()), "DO_NOT_USE pixels are masked")
    _check(out["flux"].shape[1:] == (3, 48, 48), "three filters, cropped")
    _report("JWST (cal)", out, rate)


# -- Euclid: MER mosaics, BGSUB / RMS / FLAG in separate files per band ---------


def euclid(root: Path) -> None:
    bands = ("VIS", "NIR_Y", "NIR_J", "NIR_H")
    samples = []
    for i in range(N):
        sample = {}
        for b in bands:
            for kind, data in (
                ("BGSUB-MOSAIC", _sky(SIZE, SIZE, level=0.0, sigma=2.0)),
                ("MOSAIC-RMS", torch.full((SIZE, SIZE), 2.0)),
                ("MOSAIC-FLAG", _flags((SIZE, SIZE), [0, 1], torch.int32)),
            ):
                sample[f"{b}-{kind}"] = path = str(
                    root / f"EUC_MER_{kind}-{b}_{i}.fits"
                )
                torchfits.write(path, data, overwrite=True)
        samples.append(sample)
    spec = [
        Band(
            b,
            sci=Ext(0, file=f"{b}-BGSUB-MOSAIC"),
            sigma=Ext(0, file=f"{b}-MOSAIC-RMS"),
            dq=Ext(0, file=f"{b}-MOSAIC-FLAG"),
        )
        for b in bands
    ]
    ds = FitsMultiBandDataset(samples, spec)
    pipeline = Compose([RandomDihedral(), RobustNormalize(dim=(-3, -2, -1))])
    raw, out, rate = _epoch(ds, pipeline)
    _check(
        torch.allclose(raw["ivar"], torch.full_like(raw["ivar"], 0.25)),
        "ivar = 1 / RMS**2",
    )
    _check(out["flux"].shape[1] == 4, "VIS + three NISP bands")
    _report("Euclid (MER)", out, rate)


# -- Rubin: visit image, IMAGE / MASK (bit planes named in MP_* keys) / VARIANCE -


def rubin(root: Path) -> None:
    planes = {
        "BAD": 0,
        "SAT": 1,
        "INTRP": 2,
        "CR": 3,
        "EDGE": 4,
        "DETECTED": 5,
        "NO_DATA": 8,
    }
    mask_header = {"EXTNAME": "MASK", **{f"MP_{k}": v for k, v in planes.items()}}
    files = [
        _write(
            root / f"visit_image_{i}.fits",
            [
                TensorHDU(_sky(SIZE, SIZE), {"EXTNAME": "IMAGE"}),
                TensorHDU(
                    _flags((SIZE, SIZE), [0, 1, 3, 5, 8], torch.int32), mask_header
                ),
                TensorHDU(torch.full((SIZE, SIZE), 25.0), {"EXTNAME": "VARIANCE"}),
            ],
        )
        for i in range(N)
    ]
    # Bad bits by plane name, read from the header (DETECTED is not a defect).
    header = torchfits.read_header(files[0], "MASK")
    bad = [int(header[f"MP_{p}"]) for p in ("BAD", "SAT", "CR", "NO_DATA")]
    ds = FitsMultiBandDataset(
        files,
        [Band("i", sci="IMAGE", variance="VARIANCE", dq="MASK", bad_bits=bad)],
        keep_dq=True,
    )
    # Rubin detectors are not square: flips, not quarter turns.
    pipeline = Compose([Rebin(2), RandomFlip(), RobustNormalize()])
    raw, out, rate = _epoch(ds, pipeline)
    _check(out["flux"].shape[-1] == SIZE // 2, "2x2 rebinned")
    detected = raw["dq"] == (1 << planes["DETECTED"])
    _check(bool(raw["mask"][detected].all()), "DETECTED alone is not a defect")
    binned = Rebin(2)(raw)
    valid = binned["mask"]
    _check(
        torch.allclose(
            binned["ivar"][valid], torch.full_like(binned["ivar"][valid], 0.01)
        ),
        "variances add",
    )
    _report("Rubin (visit)", out, rate)


# -- Legacy Survey: brick cutouts, image-<band> / invvar-<band> tile-compressed --


def legacy(root: Path) -> None:
    bands = ("g", "r", "z")
    samples = []
    for i in range(N):
        sample = {}
        for b in bands:
            for kind, data in (
                ("image", _sky(SIZE, SIZE, level=0.0, sigma=0.01)),
                ("invvar", torch.full((SIZE, SIZE), 1e4)),
            ):
                sample[f"{kind}-{b}"] = path = str(
                    root / f"legacysurvey-{i:04d}-{kind}-{b}.fits.fz"
                )
                torchfits.write(path, data, compress=True, overwrite=True)
        samples.append(sample)
    # .fits.fz: the image is the tile-compressed HDU 1.
    spec = [
        Band(b, sci=Ext(1, file=f"image-{b}"), ivar=Ext(1, file=f"invvar-{b}"))
        for b in bands
    ]
    ds = FitsMultiBandDataset(samples, spec)
    pipeline = Compose([RandomDihedral(), IvarNoise(0.5), RobustNormalize()])
    raw, out, rate = _epoch(ds, pipeline)
    noisy = IvarNoise(0.5)(raw)["ivar"]
    _check(
        torch.allclose(noisy, torch.full_like(noisy, 1e4 / 1.25)), "ivar / (1 + 0.5**2)"
    )
    _report("Legacy Survey", out, rate)


# -- SDSS: spec-PLATE-MJD-FIBER.fits, COADD table (flux, loglam, ivar, and_mask) -


def sdss(root: Path) -> None:
    files = []
    for i in range(N):
        n = 3800 + 10 * i  # spectra differ in length
        path = str(root / f"spec-1234-56789-{i:04d}.fits")
        torchfits.table.write(
            path,
            {
                "flux": _sky(n, level=10.0, sigma=1.0),
                "loglam": torch.linspace(3.5798, 3.5798 + 1e-4 * (n - 1), n),
                "ivar": torch.full((n,), 1.0),
                "and_mask": _flags((n,), [16, 17, 18], torch.int32),
            },
            extname="COADD",
            overwrite=True,
        )
        files.append(path)
    ds = FitsSpectrumDataset(
        files,
        hdu=1,
        column="flux",
        ivar_column="ivar",
        mask_column="and_mask",
        wavelength_column="loglam",
        mask_is_dq=True,
    )
    norm = RobustNormalize(dim=(-1,))
    raw, out, rate = _epoch(ds, lambda batch: norm(batch), pad=True)
    _check(
        out["flux"].shape[-1] == 3800 + 10 * (N - 1), "padded to the longest spectrum"
    )
    _report("SDSS (spec)", out, rate)


# -- DESI: coadd, per-arm B/R/Z _FLUX/_IVAR/_MASK rows + shared _WAVELENGTH -----


def desi(root: Path) -> None:
    targets, arms = N, {"B": (3600.0, 2751), "R": (5760.0, 2326), "Z": (7520.0, 2881)}
    hdus = []
    for arm, (start, n) in arms.items():
        hdus += [
            TensorHDU(
                torch.linspace(start, start + 0.8 * (n - 1), n),
                {"EXTNAME": f"{arm}_WAVELENGTH"},
            ),
            TensorHDU(
                _sky(targets, n, level=1.0, sigma=0.1), {"EXTNAME": f"{arm}_FLUX"}
            ),
            TensorHDU(torch.full((targets, n), 100.0), {"EXTNAME": f"{arm}_IVAR"}),
            TensorHDU(
                _flags((targets, n), [0, 1], torch.int32), {"EXTNAME": f"{arm}_MASK"}
            ),
        ]
    path = _write(root / "coadd-main-dark-10032.fits", hdus)
    names = list(arms)
    # One sample per target row; the arms concatenate into one spectrum.
    ds = ConcatDataset(
        [
            FitsSpectrumDataset(
                [path],
                hdu=[f"{a}_FLUX" for a in names],
                ivar_hdu=[f"{a}_IVAR" for a in names],
                mask_hdu=[f"{a}_MASK" for a in names],
                wavelength_hdu=[f"{a}_WAVELENGTH" for a in names],
                mask_is_dq=True,
                row=row,
                layout="concat",
            )
            for row in range(targets)
        ]
    )
    norm = RobustNormalize(dim=(-1,))
    raw, out, rate = _epoch(ds, lambda batch: norm(batch))
    total = sum(n for _, n in arms.values())
    _check(
        out["flux"].shape[-1] == total and out["wavelength"].shape[-1] == total,
        "B+R+Z concatenated",
    )
    _report("DESI (coadd)", out, rate)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="torchfits_surveys_") as tmp:
        root = Path(tmp)
        print(f"{N} samples per survey, batch {BATCH}, num_workers=0, warm epoch")
        for recipe in (hst, jwst, euclid, rubin, legacy, sdss, desi):
            recipe(root)
    print("All survey recipes passed")


if __name__ == "__main__":
    main()
