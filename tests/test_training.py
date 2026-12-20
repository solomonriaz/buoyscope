"""Exercise gradients and PyTorch/NumPy parity with a small synthetic batch."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from buoyscope.design import condition as numpy_condition
from buoyscope.kernel import SCALE, apply_gates, columns
from buoyscope.runtime import Lab

torch = pytest.importorskip("torch")
from buoyscope.train import Fold, components, condition, network, tensor  # noqa: E402


def test_differentiable_posterior_matches_runtime():
    lab = Lab()
    rng = np.random.default_rng(888)
    ix = rng.choice(len(lab.index), 60, replace=False)
    x = lab.basis.design(4)
    model = network(x.shape[1])
    model.load_state_dict({k: tensor(v) for k, v in lab.params.items()})
    gates = (SCALE * torch.tanh(model(tensor(x[ix])))).exp()
    assert_allclose(gates.detach(), apply_gates(x, lab.params)[ix], rtol=3e-6)
    cross, diag = components(lab.basis, ix, 16)
    y = rng.normal(size=(1, len(ix)))
    mean, var = condition(gates[None], tensor(y), tensor(cross), tensor(diag))
    k = columns(lab.grid.xy, lab.factors(5), ix[:16])
    gain, drop = numpy_condition(k, ix[:16])
    assert_allclose(mean.detach().numpy()[0], (gain @ y[0, :16])[ix[16:]], atol=1e-5)
    prior = (lab.factors(5) ** 2).sum(1)
    assert_allclose(var.detach().numpy()[0], (prior - drop)[ix[16:]], atol=1e-5)
    (mean.square().mean() + var.log().mean()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert all(p.grad.norm() > 0 for p in model.parameters())


def test_overlapping_temporal_masks_rejected_before_fitting():
    mask = np.array([True, False, True])
    with pytest.raises(ValueError, match="includes"):
        Fold.build(None, mask, mask.copy())
