"""Regression and parity tests for the matched Lorentz model.

The Lorentz model is expected to reproduce the Poincare optimisation path
exactly up to floating-point round-off.  These tests run in float64 so the
intrinsic agreement can be checked at ~1e-10 (features/init) and ~1e-8
(one optimiser step).
"""

import hashlib
import os
import sys
import warnings

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hype import build_model  # noqa: E402
from hype.manifolds import LorentzManifold, PoincareManifold  # noqa: E402
from hype.rsgd import RiemannianSGD  # noqa: E402


@pytest.fixture(autouse=True)
def _float64():
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)


BASE_OPT = {
    'model': 'hyla',
    'he_dim': 6,
    'hyla_dim': 11,
    'lambda_scale': 0.07,
    'sparse': True,
}


def make_model(manifold, seed, n=13, sparse=True, **overrides):
    opt = dict(BASE_OPT, manifold=manifold, sparse=sparse)
    opt.update(overrides)
    torch.manual_seed(seed)
    return build_model(opt, n)


def ball_coords(model):
    weight = model.lt.weight.detach()
    if getattr(model.manifold, 'is_lorentz', False):
        return weight[..., 1:] / (weight[..., :1] + 1)
    return weight


def to_lorentz(z):
    r2 = z.pow(2).sum(dim=-1, keepdim=True)
    denom = 1 - r2
    return torch.cat([(1 + r2) / denom, 2 * z / denom], dim=-1)


def ldot(u, v, keepdim=False):
    uv = u * v
    uv = uv.clone()
    uv[..., 0] *= -1
    return uv.sum(dim=-1, keepdim=keepdim)


def set_weights(model, z):
    with torch.no_grad():
        if getattr(model.manifold, 'is_lorentz', False):
            model.lt.weight.copy_(to_lorentz(z))
        else:
            model.lt.weight.copy_(z)


def digest(tensors):
    h = hashlib.sha256()
    for tensor in tensors:
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Initialisation and constants
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 43])
def test_init_and_constants_match_poincare(seed):
    poincare = make_model('poincare', seed, sparse=False)
    lorentz = make_model('lorentz', seed, sparse=False)

    # Constants must be drawn from the exact same RNG stream.
    assert torch.equal(poincare.Lambdas, lorentz.Lambdas)
    assert torch.equal(poincare.boundary, lorentz.boundary)
    assert torch.equal(poincare.bias, lorentz.bias)

    # The Lorentz table must be the isometric image of the Poincare init.
    assert torch.allclose(
        ball_coords(lorentz), poincare.lt.weight, atol=1e-12, rtol=0)
    # And it must lie on the hyperboloid.
    x = lorentz.lt.weight
    assert torch.allclose(
        ldot(x, x) + 1, torch.zeros_like(ldot(x, x)), atol=1e-12, rtol=0)


# ---------------------------------------------------------------------------
# Feature isometry
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 43])
def test_feature_isometry(seed):
    n, d, fdim = 64, 8, 32
    poincare = make_model(
        'poincare', seed, n=n, he_dim=d, hyla_dim=fdim)
    lorentz = make_model(
        'lorentz', seed, n=n, he_dim=d, hyla_dim=fdim)

    # Interior points (the initial isometric configuration).
    assert torch.allclose(poincare(), lorentz(), atol=1e-10, rtol=0)

    # Near-boundary points, but still inside the 1 - 1e-5 cap.
    torch.manual_seed(seed + 1000)
    z = torch.randn(n, d)
    radii = torch.linspace(0, 0.9999, n).unsqueeze(-1)
    z = z / z.norm(dim=-1, keepdim=True) * radii
    set_weights(poincare, z)
    set_weights(lorentz, z)

    assert torch.allclose(poincare(), lorentz(), atol=1e-10, rtol=0)


# ---------------------------------------------------------------------------
# Gradient clipping
# ---------------------------------------------------------------------------
def test_sparse_lorentz_rgrad_respects_clip_limit():
    model = make_model('lorentz', 0, n=8, sparse=True)
    z = torch.tensor([
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0, 0.0, 0.0],
        [0.9999, 0.0, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.9999, 0.0, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.9999, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.9999, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.0, 0.9999, 0.0],
    ])
    set_weights(model, z)
    p = model.lt.weight.detach()

    indices = torch.arange(p.size(0)).unsqueeze(0)
    # Large ambient Euclidean gradient on every row.
    values = torch.full((p.size(0), p.size(1)), 1e5)
    d_p = torch.sparse_coo_tensor(indices, values, p.size())
    out = model.manifold.rgrad(p, d_p)

    got = ldot(out._values(), out._values()).clamp_min(0).sqrt()
    x0 = p.index_select(0, indices.squeeze(0)).narrow(-1, 0, 1).squeeze(-1)
    limit = 5 * (1 + x0)
    assert torch.all(got <= limit + 1e-9)


def test_sparse_rgrad_clip_matches_poincare():
    """The sparse Lorentz clip must equal the Poincare ball clip row-wise.

    The two gradients are constructed so that they represent the same
    geometric gradient: `g_x = J^T g_z` with z = xbar / (x0 + 1).
    """
    n, d = 8, 6
    torch.manual_seed(7)
    z = torch.randn(n, d)
    radii = torch.tensor(
        [0.0, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.2]).unsqueeze(-1)
    z = z / z.norm(dim=-1, keepdim=True) * radii
    x = to_lorentz(z)

    torch.manual_seed(9)
    g_z = torch.randn(n, d) * 1e4

    poincare = PoincareManifold()
    lorentz = LorentzManifold()
    indices = torch.arange(n).unsqueeze(0)

    d_p = torch.sparse_coo_tensor(indices, g_z.clone(), (n, d))
    w_poincare = poincare.rgrad(z, d_p)._values()

    x0 = x.narrow(-1, 0, 1)
    g_x = torch.cat([
        -(z * g_z).sum(dim=-1, keepdim=True) / (x0 + 1),
        g_z / (x0 + 1),
    ], dim=-1)
    d_p = torch.sparse_coo_tensor(indices, g_x, (n, d + 1))
    v_lorentz = lorentz.rgrad(x, d_p)._values()
    _, w_lorentz = lorentz._to_poincare_tangent(x, v_lorentz)

    assert torch.allclose(w_lorentz, w_poincare, atol=1e-8, rtol=0)
    norms = w_poincare.norm(dim=-1)
    assert (norms <= 5 + 1e-9).all()
    assert (norms >= 5 - 1e-9).any()  # clip was actually exercised


def test_near_boundary_one_step_equivalence():
    n, d, fdim = 8, 6, 9
    torch.manual_seed(7)
    z = torch.randn(n, d)
    radii = torch.tensor(
        [0.0, 0.5, 0.9, 0.99, 0.999, 0.9999, 0.99999, 0.2]).unsqueeze(-1)
    z = z / z.norm(dim=-1, keepdim=True) * radii

    for lr in (1e-3, 0.1, 1.0):
        poincare = make_model(
            'poincare', 3, n=n, he_dim=d, hyla_dim=fdim, sparse=True)
        lorentz = make_model(
            'lorentz', 3, n=n, he_dim=d, hyla_dim=fdim, sparse=True)
        set_weights(poincare, z)
        set_weights(lorentz, z)

        optim_p = RiemannianSGD(poincare.optim_params(), lr=lr)
        optim_l = RiemannianSGD(lorentz.optim_params(), lr=lr)

        def loss_fn(features):
            # Large scale stresses the update for rows close to the boundary.
            return 1e6 * (features ** 2).sum()

        optim_p.zero_grad()
        loss_fn(poincare()).backward()
        optim_p.step()

        optim_l.zero_grad()
        loss_fn(lorentz()).backward()
        optim_l.step()

        # Trigger the forward-domain cap/renormalisation on both models.
        poincare()
        lorentz()

        assert torch.allclose(
            ball_coords(poincare), ball_coords(lorentz),
            atol=1e-10, rtol=0)


# ---------------------------------------------------------------------------
# One optimiser step
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("lr", [1e-4, 1.0])
@pytest.mark.parametrize("seed", [0, 43])
def test_one_step_poincare_equiv(seed, lr):
    poincare = make_model('poincare', seed)
    lorentz = make_model('lorentz', seed)

    optim_p = RiemannianSGD(poincare.optim_params(), lr=lr)
    optim_l = RiemannianSGD(lorentz.optim_params(), lr=lr)

    def loss_fn(features):
        return (features ** 2).sum() + 0.1 * features.sum()

    optim_p.zero_grad()
    loss_fn(poincare()).backward()
    optim_p.step()

    optim_l.zero_grad()
    loss_fn(lorentz()).backward()
    optim_l.step()

    # Run forward once more to apply the same domain cap as the trainer does.
    poincare()
    lorentz()

    assert torch.allclose(
        ball_coords(poincare), ball_coords(lorentz), atol=1e-8, rtol=0)


def test_repeated_optimizer_steps_match():
    """Exercise several steps, including the forward domain cap each time."""
    poincare = make_model('poincare', 11)
    lorentz = make_model('lorentz', 11)

    optim_p = RiemannianSGD(poincare.optim_params(), lr=0.05)
    optim_l = RiemannianSGD(lorentz.optim_params(), lr=0.05)

    def loss_fn(features):
        return (features ** 2).mean() + 0.1 * features.sum()

    for _ in range(5):
        optim_p.zero_grad()
        features_p = poincare()
        loss_fn(features_p).backward()
        optim_p.step()

        optim_l.zero_grad()
        features_l = lorentz()
        loss_fn(features_l).backward()
        optim_l.step()

        # The trainers run a forward pass (which applies the domain cap)
        # before the next loss; compare that state as well.
        features_p = poincare()
        features_l = lorentz()
        assert torch.allclose(features_p, features_l, atol=1e-8, rtol=0)
        assert torch.allclose(
            ball_coords(poincare), ball_coords(lorentz), atol=1e-8, rtol=0)


# ---------------------------------------------------------------------------
# Native exp retraction and guard
# ---------------------------------------------------------------------------
def test_exp_retraction_differs_from_poincare_equiv():
    z = torch.randn(8, 6) * 0.2
    models = {}
    for retraction in ('poincare_equiv', 'exp'):
        model = make_model(
            'lorentz', 3, n=8, lorentz_retraction=retraction)
        set_weights(model, z)
        optim = RiemannianSGD(model.optim_params(), lr=0.1)
        optim.zero_grad()
        (model() ** 2).sum().backward()
        optim.step()
        models[retraction] = model

    diff = (ball_coords(models['poincare_equiv'])
            - ball_coords(models['exp'])).abs().max()
    assert diff > 1e-3


def test_exp_guard_and_step_cap():
    n, d = 8, 6
    torch.manual_seed(7)
    z = torch.randn(n, d) * 0.2

    # Huge tangent without a cap: non-finite rows are reverted and reported.
    model = make_model(
        'lorentz', 3, n=n, he_dim=d, lorentz_retraction='exp')
    set_weights(model, z)
    before = model.lt.weight.detach().clone()
    huge_tangent = torch.ones_like(model.lt.weight.data) * 1e6
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.manifold.expm(model.lt.weight.data, huge_tangent)
    assert model.manifold.exp_guard_count > 0
    assert any('non-finite' in str(w.message) for w in caught)
    assert torch.isfinite(model.lt.weight).all()
    assert torch.equal(model.lt.weight, before)

    # With a step cap the native map stays finite and no guard is needed.
    model = make_model(
        'lorentz', 3, n=n, he_dim=d,
        lorentz_retraction='exp', lorentz_step_cap=1.0)
    set_weights(model, z)
    huge_tangent = torch.ones_like(model.lt.weight.data) * 1e6
    model.manifold.expm(model.lt.weight.data, huge_tangent)
    assert model.manifold.exp_guard_count == 0
    assert torch.isfinite(model.lt.weight).all()


# ---------------------------------------------------------------------------
# Build options
# ---------------------------------------------------------------------------
def test_build_model_lorentz_options():
    default = make_model('lorentz', 0)
    assert default.manifold.retraction == 'poincare_equiv'
    assert default.manifold.norm_clip is None

    native = make_model(
        'lorentz', 0, lorentz_retraction='exp', lorentz_step_cap=2.5)
    assert native.manifold.retraction == 'exp'
    assert native.manifold.norm_clip == 2.5


# ---------------------------------------------------------------------------
# Poincare bit-for-bit regression
# ---------------------------------------------------------------------------
def test_poincare_outputs_are_bit_for_bit_unchanged():
    """Digests captured from the pre-change Poincare implementation."""
    opt = {
        'manifold': 'poincare',
        'model': 'hyla',
        'he_dim': 6,
        'hyla_dim': 11,
        'lambda_scale': 0.07,
        'sparse': False,
    }
    torch.manual_seed(20241208)
    model = build_model(opt, 13)

    assert digest([
        model.lt.weight, model.Lambdas, model.boundary, model.bias,
    ]) == '30da3bec536cd0ff7ce21c3f5e840de68678b915fb783d54fd6e57fe8b6b3753'

    features = model()
    assert digest([features]) == (
        'f20f1632517612525add6284b102a489c1787425000ce122421aff3bf25f2721')

    optim = RiemannianSGD(model.optim_params(), lr=0.05)
    optim.zero_grad()
    (features ** 2).sum().backward()
    optim.step()
    assert digest([model.lt.weight]) == (
        'a8724ea22757c2244766deac6e92e306cbe36c59306687819e8efff7a6e7e090')

    assert digest([model()]) == (
        'ee5bc4277c215e5c666f2c5612962b253f9d9edd98bcbc44591649bd352175ea')
