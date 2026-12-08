#!/usr/bin/env python3
# Copyright (c) 2018-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

import warnings

import numpy as np
import torch as th
from torch.autograd import Function
from torch.nn import Embedding

from hype.common import acosh
from .manifold import Manifold


class LorentzManifold(Manifold):
    __slots__ = [
        "eps", "_eps", "norm_clip", "max_norm", "debug",
        "retraction", "step_cap", "ball_eps", "ball_max_norm",
        "exp_guard_count", "_exp_guard_warned",
    ]

    # Used by `hype.models.HyLa` to pick the Lorentz-native feature formula.
    is_lorentz = True

    def __init__(self, eps=1e-12, _eps=1e-5, norm_clip=None, max_norm=None,
            debug=False, K=None, retraction='poincare_equiv', step_cap=None,
            **kwargs):
        self.eps = eps
        self._eps = _eps
        self.debug = debug
        self.K = K
        self.retraction = retraction
        self.step_cap = step_cap
        # `norm_clip` is kept as an alias for the native exponential-map step
        # cap.  It is disabled by default so `exp` is the unclipped native map.
        self.norm_clip = step_cap if step_cap is not None else norm_clip
        # Matched-mode domain cap: the Poincare ball uses |z| <= 1 - eps.
        self.ball_eps = _eps
        self.ball_max_norm = 1 - self.ball_eps
        if max_norm is None:
            r = self.ball_max_norm
            max_norm = 2 * r / (1 - r * r)
        self.max_norm = max_norm
        self.exp_guard_count = 0
        self._exp_guard_warned = False
        if K is not None:
            self.inner_radius = 2 * self.K / (1 + np.sqrt(1 + 4 * self.K * self.K))
        if retraction not in ('poincare_equiv', 'exp'):
            raise ValueError(
                "lorentz retraction must be 'poincare_equiv' or 'exp', "
                f"got {retraction!r}"
            )

    def allocate_lt(self, N, dim, sparse):
        # `nn.Embedding(N, dim)` in the Poincare model consumes N * dim
        # normal draws in its constructor.  Reproduce that RNG advance so the
        # subsequent init/constants are drawn from the same stream, then build
        # the (N, dim + 1) Lorentz table without consuming more randomness.
        th.empty(N, dim).normal_()
        return Embedding(N, dim + 1, sparse=sparse, _weight=th.empty(N, dim + 1))

    def init_weights(self, w, irange=1e-4):
        """Initialise from the same Poincare-shaped draw used by Poincare.

        Drawing a `(N, d)` uniform tensor consumes exactly the same random
        numbers as `Manifold.init_weights` does for the Poincare model.  The
        Lorentz coordinates are then obtained by the standard isometry, so the
        two models start at the same point in the ball.
        """
        d = w.weight.size(-1) - 1
        z = th.empty(
            w.weight.size(0), d,
            dtype=w.weight.dtype, device=w.weight.device,
        )
        z.uniform_(-irange, irange)
        with th.no_grad():
            w.weight.data.copy_(self._poincare_to_lorentz(z))
        return w

    # ------------------------------------------------------------------
    # Poincare <-> Lorentz coordinate helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _poincare_to_lorentz(z):
        r2 = z.pow(2).sum(dim=-1, keepdim=True)
        denom = 1 - r2
        x0 = (1 + r2) / denom
        xbar = 2 * z / denom
        return th.cat([x0, xbar], dim=-1)

    def _poincare_to_lorentz_capped(self, z):
        """Map ball coordinates to the hyperboloid, capping like Poincare."""
        norms = z.norm(2, dim=-1, keepdim=True)
        over = (norms > self.ball_max_norm).squeeze(-1)
        if over.any():
            z = z.clone()
            z_over = z[over].clone()
            z_over.renorm_(2, 0, self.ball_max_norm)
            z[over] = z_over
        return self._poincare_to_lorentz(z)

    @staticmethod
    def _to_poincare_tangent(x, v):
        """Convert an ambient Lorentz tangent vector to Poincare coordinates.

        This is the inverse differential of z = xbar / (x0 + 1).  For an
        ambient tangent vector v = J(z) w it returns w, so adding w to z is
        exactly the first-order Poincare update.
        """
        d = x.size(-1) - 1
        x0 = x.narrow(-1, 0, 1)
        xbar = x.narrow(-1, 1, d)
        vbar = v.narrow(-1, 1, d)
        z = xbar / (x0 + 1)
        r2 = z.pow(2).sum(dim=-1, keepdim=True)
        denom = 1 - r2
        zv = (z * vbar).sum(dim=-1, keepdim=True)
        w = 0.5 * denom * vbar - (denom / (1 + r2)) * zv * z
        return z, w

    @staticmethod
    def ldot(u, v, keepdim=False):
        """Lorentzian Scalar Product"""
        uv = u * v
        uv.narrow(-1, 0, 1).mul_(-1)
        return th.sum(uv, dim=-1, keepdim=keepdim)

    def to_poincare_ball(self, u):
        x = u.clone()
        d = x.size(-1) - 1
        return x.narrow(-1, 1, d) / (x.narrow(-1, 0, 1) + 1)

    def distance(self, u, v):
        d = -LorentzDot.apply(u, v)
        d.data.clamp_(min=1)
        return acosh(d, self._eps)

    def normalize(self, w):
        """Keep the embedding inside the Poincare-equivalent domain.

        The Poincare model caps |z| <= 1 - eps in `forward`.  In Lorentz
        coordinates this is |xbar| <= 2 r / (1 - r^2) with r = 1 - eps.
        Rows that are already inside the cap are left bit-for-bit untouched.
        """
        if isinstance(w, Embedding):
            w = w.weight
        d = w.size(-1) - 1
        x0 = w.narrow(-1, 0, 1)
        narrowed = w.narrow(-1, 1, d)

        z = narrowed / (x0 + 1)
        norms = z.norm(2, dim=-1)
        over = norms > self.ball_max_norm
        if over.any():
            z_over = z[over].clone()
            z_over.renorm_(2, 0, self.ball_max_norm)
            r2 = z_over.pow(2).sum(dim=-1, keepdim=True)
            denom = 1 - r2
            w[over, 0] = ((1 + r2) / denom).squeeze(-1)
            w[over, 1:] = 2 * z_over / denom

        if self.K is not None:
            # Push embeddings outside of `inner_radius`.
            x0 = w.narrow(-1, 0, 1)
            narrowed = w.narrow(-1, 1, d)
            w0 = x0.squeeze(-1)
            wnrm = narrowed.norm(2, dim=-1) / (1 + w0)
            scal = th.ones_like(wnrm)
            ix = wnrm < (self.inner_radius + self._eps)
            scal[ix] = (self.inner_radius + self._eps) / wnrm[ix].clamp_min(self.eps)
            narrowed.mul_(scal.unsqueeze(-1))
            x0.copy_((1 + narrowed.pow(2).sum(dim=-1, keepdim=True)).sqrt_())
        return w

    def normalize_tan(self, x_all, v_all):
        d = v_all.size(1) - 1
        x = x_all.narrow(1, 1, d)
        xv = th.sum(x * v_all.narrow(1, 1, d), dim=1, keepdim=True)
        tmp = 1 + th.sum(th.pow(x_all.narrow(1, 1, d), 2), dim=1, keepdim=True)
        tmp.sqrt_().clamp_(min=self._eps)
        v_all.narrow(1, 0, 1).copy_(xv / tmp)
        return v_all

    def rgrad(self, p, d_p):
        """Riemannian gradient for hyperboloid.

        Sparse gradients are clipped to the Lorentz norm
        `5 * (1 + x0)`.  This is exactly the Poincare ball clip
        `||rgrad||_2 <= 5` because the two norms differ by the factor
        `2 / (1 - |z|^2) = 1 + x0`.
        """
        if d_p.is_sparse:
            ix = d_p._indices().squeeze(0)
            u = d_p._values()
            x = p.index_select(0, ix)
        else:
            u = d_p
            x = p
        u.narrow(-1, 0, 1).mul_(-1)
        u.addcmul_(self.ldot(x, u, keepdim=True).expand_as(x), x)
        if d_p.is_sparse:
            vnorm = self.ldot(u, u).clamp_min(0).sqrt()
            limit = 5 * (1 + x.narrow(-1, 0, 1).squeeze(-1))
            scale = (limit / vnorm.clamp_min(self.eps)).clamp(max=1.0)
            u.mul_(scale.unsqueeze(-1))
        return d_p

    def expm(self, p, d_p, lr=None, out=None, normalize=False):
        """Retraction.

        `poincare_equiv` (default) reproduces the Poincare Euclidean update
        exactly: the ambient tangent is converted to ball coordinates, the
        first-order step is added there, and the result is mapped back.
        `exp` uses the native hyperboloid exponential map.
        """
        if out is None:
            out = p
        if lr is not None:
            if d_p.is_sparse:
                d_p = th.sparse_coo_tensor(
                    d_p._indices(), d_p._values() * (-lr), d_p.size())
            else:
                d_p = d_p * (-lr)
        if self.retraction == 'poincare_equiv':
            return self._expm_poincare_equiv(p, d_p, out=out, normalize=normalize)
        return self._expm_native(p, d_p, out=out, normalize=normalize)

    def _expm_poincare_equiv(self, p, d_p, out=None, normalize=False):
        if out is None:
            out = p
        if d_p.is_sparse:
            ix = d_p._indices().squeeze(0)
            d_val = d_p._values()
            p_val = p.index_select(0, ix)
            z, w = self._to_poincare_tangent(p_val, d_val)
            z_new = z + w
            x_new = self._poincare_to_lorentz_capped(z_new)
            out.index_copy_(0, ix, x_new)
        else:
            z, w = self._to_poincare_tangent(p, d_p)
            z_new = z + w
            x_new = self._poincare_to_lorentz_capped(z_new)
            out.copy_(x_new)
        if normalize:
            self.normalize(out)
        return out

    def _expm_native(self, p, d_p, out=None, normalize=False):
        if out is None:
            out = p
        if d_p.is_sparse:
            ix = d_p._indices().squeeze(0)
            d_val = d_p._values()
            # This pulls `ix` out of the original embedding table, which could
            # be in a corrupted state.  normalize it to fix it back to the
            # surface of the hyperboloid...
            p_val = self.normalize(p.index_select(0, ix))
            ldv = self.ldot(d_val, d_val, keepdim=True)
            if self.debug:
                assert bool((ldv > 0).all()), "Tangent norm must be greater 0"
                assert bool(th.isfinite(ldv).all()), "Tangent norm includes NaNs/Infs"
            nd_p = ldv.clamp_(min=0).sqrt_()
            t = nd_p.clone() if self.norm_clip is None else th.clamp(nd_p, max=self.norm_clip)
            nd_p.clamp_(min=self.eps)
            newp = (th.cosh(t) * p_val).addcdiv_(th.sinh(t) * d_val, nd_p)
            if normalize:
                newp = self.normalize(newp)
            finite = th.isfinite(newp).all(dim=-1)
            if not bool(finite.all()):
                self._report_exp_guard(int((~finite).sum().item()))
                newp = th.where(finite.unsqueeze(-1), newp, p_val)
            out.index_copy_(0, ix, newp)
        else:
            ldv = self.ldot(d_p, d_p, keepdim=True)
            if self.debug:
                assert bool((ldv > 0).all()), "Tangent norm must be greater 0"
                assert bool(th.isfinite(ldv).all()), "Tangent norm includes NaNs/Infs"
            nd_p = ldv.clamp_(min=0).sqrt_()
            t = nd_p.clone() if self.norm_clip is None else th.clamp(nd_p, max=self.norm_clip)
            nd_p.clamp_(min=self.eps)
            newp = (th.cosh(t) * p).addcdiv_(th.sinh(t) * d_p, nd_p)
            if normalize:
                newp = self.normalize(newp)
            finite = th.isfinite(newp).all(dim=-1)
            if not bool(finite.all()):
                self._report_exp_guard(int((~finite).sum().item()))
                newp = th.where(finite.unsqueeze(-1), newp, p)
            out.copy_(newp)
        return out

    def _report_exp_guard(self, n_bad):
        self.exp_guard_count += n_bad
        if not self._exp_guard_warned:
            warnings.warn(
                "Lorentz exp map produced non-finite values for "
                f"{n_bad} row(s); those rows were left unchanged. "
                "Consider -lorentz_step_cap to bound the step."
            )
            self._exp_guard_warned = True

    def logm(self, x, y):
        """Logarithmic map on the Lorenz Manifold"""
        xy = th.clamp(self.ldot(x, y).unsqueeze(-1), max=-1)
        v = acosh(-xy, self.eps).div_(
            th.clamp(th.sqrt(xy * xy - 1), min=self._eps)
        ) * th.addcmul(y, xy, x)
        return self.normalize_tan(x, v)

    def ptransp(self, x, y, v, ix=None, out=None):
        """Parallel transport for hyperboloid"""
        if ix is not None:
            v_ = v
            x_ = x.index_select(0, ix)
            y_ = y.index_select(0, ix)
        elif v.is_sparse:
            ix, v_ = v._indices().squeeze(), v._values()
            x_ = x.index_select(0, ix)
            y_ = y.index_select(0, ix)
        else:
            raise NotImplementedError
        xy = self.ldot(x_, y_, keepdim=True).expand_as(x_)
        vy = self.ldot(v_, y_, keepdim=True).expand_as(x_)
        vnew = v_ + vy / (1 - xy) * (x_ + y_)
        if out is None:
            return vnew
        else:
            out.index_copy_(0, ix, vnew)

    def half_aperture(self, u):
        eps = self.eps
        d = u.size(-1) - 1
        sqnu = th.sum(u.narrow(-1, 1, d) ** 2, dim=-1) / (1 + u.narrow(-1, 0, 1)
            .squeeze(-1)) ** 2
        sqnu.clamp_(min=0, max=1 - eps)
        return th.asin((self.inner_radius * (1 - sqnu) / th.sqrt(sqnu))
            .clamp(min=-1 + eps, max=1 - eps))

    def angle_at_u(self, u, v):
        uvldot = LorentzDot.apply(u, v)
        u0 = u.narrow(-1, 0, 1).squeeze(-1)
        num = th.add(v.narrow(-1, 0, 1).squeeze(-1), th.mul(u0, uvldot))
        tmp = th.pow(uvldot, 2) - 1.
        den = th.sqrt(th.pow(u0, 2) - 1.) * th.sqrt(tmp.clamp_(min=self.eps))
        frac = th.div(num, den)
        if self.debug and (frac != frac).any():
            import ipdb; ipdb.set_trace()
        frac.data.clamp_(min=-1 + self.eps, max=1 - self.eps)
        ksi = frac.acos()
        return ksi

    def norm(self, u):
        if isinstance(u, Embedding):
            u = u.weight
        d = u.size(-1) - 1
        sqnu = th.sum(u.narrow(-1, 1, d) ** 2, dim=-1)
        sqnu = sqnu / (1 + u.narrow(-1, 0, 1).squeeze(-1)) ** 2
        return sqnu.sqrt()


class LorentzDot(Function):
    @staticmethod
    def forward(ctx, u, v):
        ctx.save_for_backward(u, v)
        return LorentzManifold.ldot(u, v)

    @staticmethod
    def backward(ctx, g):
        u, v = ctx.saved_tensors
        g = g.unsqueeze(-1).expand_as(u).clone()
        g.narrow(-1, 0, 1).mul_(-1)
        return g * v, g * u
