"""``torch.compile`` traces the transforms without graph breaks (plan ML-3,
the transforms side): no host read-back, no class mutation, no warning and no
storage-pointer check inside a traced ``forward``.

``fullgraph=True`` turns any graph break into an error; the ``eager`` backend
keeps the test to Dynamo's tracing (no code generation), and the compiled
result must equal the eager one.
"""

from __future__ import annotations

from typing import Any, Callable

import pytest
import torch

import torchfits.transforms as tf

pytestmark = [
    pytest.mark.filterwarnings("ignore:.*is nonlinear"),
    pytest.mark.skipif(
        not hasattr(torch, "compile"), reason="torch.compile unavailable"
    ),
]

CASES: dict[str, Callable[[], Any]] = {
    "ZScaleNormalize": lambda: tf.ZScaleNormalize(),
    "ZScaleNormalize-iraf": lambda: tf.ZScaleNormalize(algorithm="iraf"),
    "RobustNormalize": lambda: tf.RobustNormalize(),
    "SigmaNormalize": lambda: tf.SigmaNormalize(),
    "MinMaxNormalize": lambda: tf.MinMaxNormalize(),
    "PercentileClipNormalize": lambda: tf.PercentileClipNormalize(),
    "GlobalScalarNorm": lambda: tf.GlobalScalarNorm(dim=(-3, -2, -1)),
    "InterquantileScale": lambda: tf.InterquantileScale(dim=(-3, -2, -1)),
    "SigmaClip": lambda: tf.SigmaClip(),
    "AsymmetricSigmaClip": lambda: tf.AsymmetricSigmaClip(),
    "pipeline": lambda: tf.Compose(
        [
            tf.MeshBackgroundSubtract(mesh=(4, 4)),
            tf.ArcsinhStretch(a=0.1),
            tf.LogStretch(),
            tf.SqrtStretch(),
            tf.AffineTransform(2.0, 1.0),
            tf.BackgroundSubtract(),
            tf.ZScaleNormalize(),
        ]
    ),
}


def _flux(out: Any) -> torch.Tensor:
    return out.flux if isinstance(out, tf.Payload) else out


@pytest.mark.parametrize("payload", [False, True], ids=["tensor", "payload"])
@pytest.mark.parametrize("name", list(CASES))
def test_compiles_without_graph_breaks(name: str, payload: bool) -> None:
    # The pipeline (which carries the mesh background, the slowest to trace)
    # runs once, as a payload; two normalizers cover the payload path alone.
    if name == "pipeline" and not payload:
        pytest.skip("pipeline traced as a payload")
    if payload and name not in (
        "pipeline",
        "PercentileClipNormalize",
        "ZScaleNormalize",
    ):
        pytest.skip("payload path covered by the pipeline and two normalizers")
    x = 100.0 + torch.randn(2, 3, 32, 32, generator=torch.Generator().manual_seed(0))
    x[0, 1, 3, 4] = float("nan")
    inp: Any = tf.Payload(flux=x, ivar=torch.ones_like(x)) if payload else x
    want = _flux(CASES[name]()(inp))
    torch._dynamo.reset()
    t = CASES[name]()
    compiled = torch.compile(lambda v: t(v), backend="eager", fullgraph=True)
    got = _flux(compiled(inp))
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5, equal_nan=True)
