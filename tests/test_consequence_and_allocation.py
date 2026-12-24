"""Unit tests for Consequence Models A/B/C and Budget Allocation algorithms."""

import unittest
import numpy as np
import torch

from src.allocation.allocators import (
    allocate_all_human,
    allocate_all_llm,
    allocate_confidence_coannotating,
    allocate_consequence_greedy,
    allocate_consequence_ip,
    allocate_highest_error_rate_first,
    allocate_random,
    allocate_weakest_node_first,
)
from src.consequence.models import (
    CapabilityGraphGNN,
    ModelALinearSurrogate,
    ModelBAdditiveDecomposed,
    build_node_features,
    gaussian_nll_loss,
)


class TestConsequenceAndAllocation(unittest.TestCase):
    def test_models_a_b_c(self):
        N, V = 20, 12
        rng = np.random.default_rng(42)
        init_m = rng.uniform(0.1, 0.5, size=V)
        err_r = rng.uniform(0.3, 0.8, size=V)
        err_t = rng.uniform(0.0, 0.2, size=(V, 7))
        X = np.stack(
            [
                build_node_features(
                    init_m,
                    rng.integers(0, 50, size=V).astype(float),
                    rng.integers(0, 50, size=V).astype(float),
                    err_r,
                    err_t,
                )
                for _ in range(N)
            ]
        )
        Y = rng.normal(0.0, 0.05, size=(N, V)).astype(np.float32)
        adj = (rng.uniform(0, 1, size=(V, V)) > 0.7).astype(np.float32)

        ma = ModelALinearSurrogate()
        ma.fit(X[:15], Y[:15])
        ma.calibrate(X[15:], Y[15:])
        mu_a, sig_a = ma.predict(X[15:])
        self.assertEqual(mu_a.shape, (5, V))
        self.assertTrue(np.all(sig_a > 0))

        mb = ModelBAdditiveDecomposed(adj=adj)
        mb.fit(X[:15], Y[:15])
        mb.calibrate(X[15:], Y[15:])
        mu_b, sig_b = mb.predict(X[15:])
        self.assertEqual(mu_b.shape, (5, V))

        mc = CapabilityGraphGNN(in_dim=X.shape[-1], num_nodes=V, hidden_dim=32, heads=4)
        n_params = sum(p.numel() for p in mc.parameters())
        self.assertLess(n_params, 200_000)
        mu_c, sig_c = mc(torch.from_numpy(X[:4]), torch.from_numpy(adj))
        loss = gaussian_nll_loss(mu_c, sig_c, torch.from_numpy(Y[:4]))
        loss.backward()
        self.assertEqual(tuple(mu_c.shape), (4, V))

    def test_allocators_and_6_baselines(self):
        nodes = [f"n{i}" for i in range(6)]
        pool = [{"uid": f"u{i}", "capabilities": [nodes[i % 6], nodes[(i + 1) % 6]]} for i in range(60)]
        lps = {r["uid"]: -0.1 * (i + 1) for i, r in enumerate(pool)}
        init_m = {n: 0.2 + 0.1 * i for i, n in enumerate(nodes)}
        err_r = {n: 0.8 - 0.1 * i for i, n in enumerate(nodes)}

        self.assertEqual(len(allocate_all_llm(pool, 20)), 0)
        self.assertEqual(len(allocate_all_human(pool, 20)), 60)
        self.assertEqual(len(allocate_random(pool, 20, seed=1)), 20)
        self.assertEqual(len(allocate_confidence_coannotating(pool, 20, lps)), 20)
        self.assertEqual(len(allocate_weakest_node_first(pool, 20, init_m)), 20)
        self.assertEqual(len(allocate_highest_error_rate_first(pool, 20, err_r, audit_cost_items=5)), 15)

        def dummy_pred(hc, tc):
            mu = 0.01 * hc - 0.02 * tc
            sig = np.full_like(mu, 0.01)
            return mu, sig

        u_g, _ = allocate_consequence_greedy(pool, nodes, 20, dummy_pred, audit_cost_items=5)
        self.assertLessEqual(len(u_g), 15)
        u_ip, _ = allocate_consequence_ip(pool, nodes, 20, dummy_pred, audit_cost_items=5)
        self.assertLessEqual(len(u_ip), 15)


if __name__ == "__main__":
    unittest.main()
