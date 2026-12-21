"""Automated integrity and equivariance verification suite for Area2Atom (T1–T7).

Run with:
    python -m unittest discover -s tests -v
or:
    pytest -v
"""

from __future__ import annotations

import math
import unittest

import numpy as np

try:
    import torch
    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([slice])
    import e3nn  # noqa: F401

    HAS_TORCH_E3NN = True
except ImportError:
    HAS_TORCH_E3NN = False

from area2atom.align import align_x0_to_eps_equivariant
from area2atom.metrics import (
    bond_jaccard,
    coordination_number_mae,
    element_aware_rmsd,
    kabsch_rmsd_ordered,
    overlap_census,
    planarity_z_rms,
    shape_descriptors,
)


def _rand_rot(rng: np.random.Generator, improper: bool = False) -> np.ndarray:
    a = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(a)
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    if improper:
        q[:, 0] *= -1.0
    return q


def _dummy_batch(sizes: list[int], seed: int = 0, dtype=None):
    import torch

    dtype = dtype or torch.float32
    g = torch.Generator().manual_seed(seed)
    pal = [79, 47, 15, 29, 28, 27, 46, 44, 8, 7, 6, 16]
    zs, ps, bs = [], [], []
    for gi, n in enumerate(sizes):
        z = torch.tensor([pal[i % len(pal)] for i in range(n)], dtype=torch.long)
        p = torch.randn(n, 3, generator=g) * 0.8
        p = p - p.mean(0, keepdim=True)
        zs.append(z)
        ps.append(p)
        bs.append(torch.full((n,), gi, dtype=torch.long))
    return torch.cat(zs), torch.cat(ps).to(dtype), torch.cat(bs)


class TestGeometryAndAlignment(unittest.TestCase):
    """Pure NumPy/SciPy verification tests (no GPU or torch required)."""

    def test_kabsch_and_permutation_rmsd(self) -> None:
        rng = np.random.default_rng(42)
        p = rng.normal(size=(7, 3)) * 2.0
        r_true = _rand_rot(rng, improper=False)
        shift = np.array([1.5, -2.3, 0.7])
        q = p @ r_true.T + shift
        self.assertLess(kabsch_rmsd_ordered(p, q), 1e-12)

        perm = np.array([2, 0, 5, 1, 6, 3, 4])
        q_perm = q[perm]
        syms = ["Au"] * 7
        self.assertLess(element_aware_rmsd(p, q_perm, syms, allow_reflection=False), 1e-12)

        r_imp = _rand_rot(rng, improper=True)
        q_mir = (p @ r_imp.T)[perm]
        self.assertGreater(element_aware_rmsd(p, q_mir, syms, allow_reflection=False), 0.1)
        self.assertLess(element_aware_rmsd(p, q_mir, syms, allow_reflection=True), 1e-12)

    def test_t6_alignment_equivariance_and_invariants(self) -> None:
        rng = np.random.default_rng(7)
        z = np.array([79, 79, 29, 29, 8, 8, 14, 14])
        x0 = rng.normal(size=(8, 3)) * 1.5
        eps = rng.normal(size=(8, 3))

        xa, za, info = align_x0_to_eps_equivariant(x0, eps, z, return_info=True)
        self.assertTrue(np.array_equal(za, z))
        self.assertAlmostEqual(float(np.linalg.det(info["rotation"])), 1.0, places=10)

        d0 = np.sort(np.linalg.norm(x0[:, None] - x0[None], axis=-1).ravel())
        da = np.sort(np.linalg.norm(xa[:, None] - xa[None], axis=-1).ravel())
        self.assertLess(float(np.abs(d0 - da).max()), 1e-10)

        for _ in range(5):
            q = _rand_rot(rng, improper=False)
            xa_rot, za_rot = align_x0_to_eps_equivariant(x0 @ q.T, eps @ q.T, z)
            self.assertTrue(np.array_equal(za_rot, za))
            self.assertLess(float(np.abs(xa_rot - xa @ q.T).max()), 1e-10)

    def test_bond_jaccard_shape_and_overlap_census(self) -> None:
        ang = np.linspace(0, 2 * math.pi, 6, endpoint=False)
        hex_xy = np.vstack(
            [[0, 0, 0], np.column_stack([2.7 * np.cos(ang), 2.7 * np.sin(ang), np.zeros(6)])]
        )
        self.assertLess(planarity_z_rms(hex_xy), 1e-12)
        sd = shape_descriptors(hex_xy)
        self.assertAlmostEqual(sd["aspect_ab"], 1.0, places=6)
        self.assertAlmostEqual(bond_jaccard(["Au"] * 7, hex_xy, hex_xy + 1.0), 1.0)
        self.assertAlmostEqual(coordination_number_mae(["Au"] * 7, hex_xy, hex_xy), 0.0)

        clashed = np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [2.7, 0.0, 0.0]])
        cen = overlap_census(
            [(["Au", "Au", "Au"], hex_xy[:3]), (["O", "O", "Au"], clashed)], threshold_A=0.5
        )
        self.assertEqual(cen["n_overlaps"], 1)
        self.assertEqual(cen["element_pair_counts"], {"O-O": 1})
        self.assertAlmostEqual(cen["same_element_share"], 1.0)


@unittest.skipUnless(HAS_TORCH_E3NN, "Requires torch and e3nn")
class TestArea2AtomModelAndSampler(unittest.TestCase):
    """Full PyTorch + e3nn architectural, equivariance, leakage, and sampling checks."""

    def test_t1_param_count_and_buffers(self) -> None:
        from area2atom.model import Area2Atom

        m = Area2Atom(area_mean=127.9, area_std=25.3, shape_mean=28.1, shape_std=4.2)
        self.assertEqual(m.n_params(), 4_030_491)
        for buf in ("ccs_mean", "ccs_std", "shape_mean", "shape_std", "rbf_center", "rbf_width"):
            self.assertIn(buf, m.state_dict())

    def test_t2_exact_e3_equivariance(self) -> None:
        from area2atom.model import Area2Atom, center_coords

        torch.manual_seed(0)
        m = Area2Atom().eval()
        rng = np.random.default_rng(11)
        for dtype, tol in ((torch.float32, 1e-4), (torch.float64, 1e-10)):
            m = m.to(dtype)
            z, pos, batch = _dummy_batch([7, 5, 9], dtype=dtype)
            B = 3
            t = torch.tensor([0.55, 0.70, 0.35], dtype=dtype)
            area = torch.tensor([100.0, 115.0, 131.0], dtype=dtype)
            with torch.no_grad():
                p0 = center_coords(pos, batch, B)
                ref = center_coords(m(z=z, pos=p0, batch=batch, t=t, area=area), batch, B)
                for imp in (False, True):
                    R = torch.tensor(_rand_rot(rng, improper=imp), dtype=dtype)
                    out = center_coords(
                        m(
                            z=z,
                            pos=center_coords(p0 @ R.T, batch, B),
                            batch=batch,
                            t=t,
                            area=area,
                        ),
                        batch,
                        B,
                    )
                    self.assertLess(float((out - ref @ R.T).abs().max()), tol)
                shift = torch.tensor([0.4, -0.3, 0.2], dtype=dtype)
                out_t = center_coords(
                    m(z=z, pos=p0 + shift, batch=batch, t=t, area=area), batch, B
                )
                self.assertLess(float((out_t - ref).abs().max()), tol)

    def test_t3_batch_isolation(self) -> None:
        from area2atom.model import Area2Atom, center_coords

        torch.manual_seed(4321)
        m = Area2Atom().eval()
        z, pos, batch = _dummy_batch([7, 6, 5, 8], seed=3)
        B = 4
        t = torch.tensor([0.5, 0.4, 0.6, 0.3])
        area = torch.tensor([98.0, 104.5, 111.0, 122.3])
        with torch.no_grad():
            p0 = center_coords(pos, batch, B)
            ref = m(z=z, pos=p0, batch=batch, t=t, area=area)
            p1 = p0.clone()
            g = torch.Generator().manual_seed(7)
            for gi in range(1, B):
                mask = batch == gi
                p1[mask] = p1[mask] + torch.randn(int(mask.sum()), 3, generator=g) * 0.6
            t1 = torch.tensor([0.5, 0.9, 0.15, 0.8])
            area1 = torch.tensor([98.0, 130.0, 91.0, 145.0])
            out = m(z=z, pos=p1, batch=batch, t=t1, area=area1)
            g0 = batch == 0
            self.assertLess(float((out[g0] - ref[g0]).abs().max()), 1e-6)

            p2 = p0.clone()
            p2[g0] = p2[g0] + torch.randn(int(g0.sum()), 3, generator=g) * 0.3
            out2 = m(z=z, pos=p2, batch=batch, t=t, area=area)
            self.assertGreater(float((out2[g0] - ref[g0]).abs().max()), 0.1)

    def test_t4_zero_leakage_canonical_guard(self) -> None:
        from area2atom.data import assert_zero_leakage

        tr = [dict(id="1", smi="Au3Cu5", z=[79] * 3 + [29] * 5)]
        va = [dict(id="2", smi="Au7", z=[79] * 7)]
        te = [dict(id="3", smi="Sn13", z=[50] * 13)]
        info = assert_zero_leakage(tr, va, te)
        self.assertEqual(info["n_train_formulas"], 1)

        bad_te = [dict(id="4", smi="Cu5Au3+", z=[29] * 5 + [79] * 3)]
        with self.assertRaises(AssertionError):
            assert_zero_leakage(tr, va, bad_te)

    def test_t5_missing_area_embedding_consistency(self) -> None:
        from area2atom.model import Area2Atom
        from area2atom.sampler import Area2AtomSampler

        torch.manual_seed(1234)
        m = Area2Atom(area_mean=120.0, area_std=20.0).eval()
        smp = Area2AtomSampler(m, device="cpu")
        z, pos, batch = _dummy_batch([6, 8], seed=5)
        t = torch.tensor([0.6, 0.35])
        area = torch.tensor([96.0, 121.0])
        with torch.no_grad():
            u1 = smp.uncond(pos, z, batch, t, area)
            u2 = m(z=z, pos=pos, batch=batch, t=t, area=area, area_drop=torch.ones(2, dtype=torch.bool))
            self.assertLess(float((u1 - u2).abs().max()), 1e-7)

    def test_t7_schedule_repulsion_and_sampling(self) -> None:
        from area2atom.losses import repulsion_penalty, sample_t
        from area2atom.model import Area2Atom
        from area2atom.sampler import Area2AtomSampler

        g = torch.Generator().manual_seed(0)
        ts = sample_t(10000, "cpu", gen=g)
        self.assertLess(float(ts.min()), 0.05)
        self.assertGreater(float(ts.max()), 0.95)
        self.assertTrue(0.45 < float(ts.median()) < 0.55)

        pos_ok = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])  # 2.5 A > 0.8 A
        pos_bad = torch.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])  # 0.25 A < 0.8 A
        bv = torch.tensor([0, 0])
        src, dst = torch.tensor([0, 1]), torch.tensor([1, 0])
        self.assertAlmostEqual(float(repulsion_penalty(pos_ok, bv, src, dst)), 0.0, places=7)
        self.assertGreater(float(repulsion_penalty(pos_bad, bv, src, dst)), 0.0)

        m = Area2Atom().eval()
        smp = Area2AtomSampler(m, device="cpu")
        z, _, batch = _dummy_batch([5, 6], seed=9)
        area = torch.tensor([95.0, 105.0])
        out = smp.sample(z, batch, B=2, n_atoms_total=11, area=area, steps=6, eta=0.35, gen=g)
        self.assertEqual(tuple(out.shape), (11, 3))
        self.assertTrue(torch.isfinite(out).all())
        self.assertLess(float(out[:5].mean(0).abs().max()), 1e-5)
        self.assertLess(float(out[5:].mean(0).abs().max()), 1e-5)


if __name__ == "__main__":
    unittest.main()
