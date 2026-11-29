"""ML-3: loader batches feed a compiled step without graph breaks.

Collation and reads run in DataLoader workers, outside the compiled region;
what crosses into it is the collated batch (tensor, payload dict or
``Payload``) and the device-side transforms. These checks trace the step with
``torch._dynamo.explain`` (no code generation, so they stay fast on CPU).
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from torchfits.data import fits_collate_fn
from torchfits.transforms import AffineTransform, ArcsinhStretch, Payload

dynamo = pytest.importorskip("torch._dynamo")


@pytest.fixture(autouse=True)
def _reset_dynamo():
    dynamo.reset()
    yield
    dynamo.reset()


def _breaks(fn, *args):
    explain = dynamo.explain(fn)(*args)
    reasons = [str(r.reason).splitlines()[0] for r in explain.break_reasons]
    return explain.graph_break_count, reasons


def _padded_spectra():
    samples = [
        {
            "flux": torch.randn(n),
            "ivar": torch.ones(n),
            "mask": torch.ones(n, dtype=torch.bool),
        }
        for n in (30, 32, 31, 32)
    ]
    return fits_collate_fn(samples, pad=True)


_MODEL = nn.Sequential(
    nn.Conv1d(2, 4, 3, padding=1),
    nn.ReLU(),
    nn.AdaptiveAvgPool1d(1),
    nn.Flatten(),
    nn.Linear(4, 3),
)


def _features(flux, ivar, mask):
    m = mask.to(flux.dtype)
    return torch.stack([flux * m, torch.sqrt(ivar) * m], dim=1)


def test_padded_payload_dict_batch_compiles_without_breaks():
    batch = _padded_spectra()

    def step(b):
        return _MODEL(_features(b["flux"], b["ivar"], b["mask"])).mean()

    assert _breaks(step, batch) == (0, [])


def test_payload_batch_compiles_without_breaks():
    padded = _padded_spectra()
    batch = fits_collate_fn(
        [Payload(flux=f, ivar=i, mask=m) for f, i, m in zip(*padded.values())]
    )
    assert isinstance(batch, Payload)

    def step(p):
        return _MODEL(_features(p.flux, p.ivar, p.mask)).mean()

    assert _breaks(step, batch) == (0, [])


@pytest.mark.parametrize(
    "transform", [ArcsinhStretch(), AffineTransform(scale=2.0, offset=1.0)]
)
def test_elementwise_device_transform_on_image_batch_has_no_breaks(transform):
    images = torch.randn(4, 3, 16, 16)
    labels = torch.arange(4)
    model = nn.Sequential(nn.Conv2d(3, 2, 3), nn.Flatten(), nn.Linear(2 * 14 * 14, 4))
    # One eager call first: the transform base class fills a per-class cache
    # with type.__setattr__ on its first call, which dynamo cannot trace
    # (transforms/base.py, _threaded_attr_names; owned by the ML-1 work).
    transform(images)

    def step(x, y):
        return nn.functional.cross_entropy(model(transform(x)), y)

    assert _breaks(step, images, labels) == (0, [])
