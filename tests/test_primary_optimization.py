"""Unit tests for Primary Pipeline optimizations (EnsembleMatchupModel & walk-forward ridge_oof)."""
import unittest
import numpy as np

from shap_monte_carlo import EnsembleMatchupModel
from combo_eval import compute_ridge_oof_weights


class EnsembleMatchupModelTest(unittest.TestCase):
    def test_antisymmetry_and_margin_calibration(self):
        rng = np.random.default_rng(42)
        n = 400
        X_pos = rng.normal(size=(n, 7))
        margins_pos = 5.0 * X_pos[:, 0] + 2.0 * X_pos[:, 1] + rng.normal(scale=6.0, size=n)
        y_pos = (margins_pos > 0).astype(int)
        seasons_pos = np.repeat(np.arange(2015, 2025), n // 10)

        X = np.vstack([X_pos, -X_pos])
        y = np.r_[y_pos, 1 - y_pos]
        margins = np.r_[margins_pos, -margins_pos]
        seasons = np.r_[seasons_pos, seasons_pos]

        mdl = EnsembleMatchupModel(C=0.1, ridge_alpha=200.0, logit_weight=0.8)
        mdl.fit(X, y, margins=margins, season_labels=seasons)

        self.assertIsNotNone(mdl.ridge_model)
        self.assertGreaterEqual(mdl.sigma, 3.0)
        self.assertLessEqual(mdl.sigma, 30.0)

        X_test = rng.normal(size=(25, 7))
        p_fwd = mdl.predict_proba(X_test)[:, 1]
        p_rev = mdl.predict_proba(-X_test)[:, 1]
        np.testing.assert_allclose(p_fwd + p_rev, 1.0, atol=1e-6)
        p_zero = mdl.predict_proba(np.zeros((1, 7)))[0, 1]
        self.assertAlmostEqual(p_zero, 0.5, places=6)

    def test_fallback_without_margins(self):
        rng = np.random.default_rng(7)
        X_pos = rng.normal(size=(100, 4))
        y_pos = (X_pos[:, 0] > 0).astype(int)
        X = np.vstack([X_pos, -X_pos])
        y = np.r_[y_pos, 1 - y_pos]
        mdl = EnsembleMatchupModel(C=0.1, ridge_alpha=200.0, logit_weight=0.8).fit(X, y)
        self.assertIsNone(mdl.ridge_model)
        p = mdl.predict_proba(X_pos)[:, 1]
        self.assertTrue(np.all((p > 0.0) & (p < 1.0)))


class RidgeOofStackingTest(unittest.TestCase):
    def test_strict_walk_forward_excludes_target_and_future(self):
        combo = ("ModelA", "ModelB")
        teams = [f"T{i}" for i in range(20)]
        rng = np.random.default_rng(0)
        # In 2015-2018, ModelA is exact and ModelB is noise
        master_scores = {}
        actual_wins = {}
        for yr in (2015, 2016, 2017, 2018):
            w = {t: float(i % 5) for i, t in enumerate(teams)}
            actual_wins[yr] = w
            master_scores[yr] = {
                "ModelA": {t: w[t] for t in teams},
                "ModelB": {t: float(rng.normal()) for t in teams},
            }
        # In 2019 (target), invert ModelA and make ModelB exact; must NOT leak into 2019 weights!
        w19 = {t: float(i % 5) for i, t in enumerate(teams)}
        actual_wins[2019] = w19
        master_scores[2019] = {
            "ModelA": {t: -w19[t] for t in teams},
            "ModelB": {t: w19[t] for t in teams},
        }
        weights_2019 = compute_ridge_oof_weights(combo, master_scores, actual_wins, target_year=2019, lam=1.0)
        np.testing.assert_allclose(weights_2019.sum(), 1.0, atol=1e-6)
        self.assertGreater(weights_2019[0], 0.75)
        self.assertLess(weights_2019[1], 0.25)

        # In 2015 (no prior seasons), must return exact uniform [0.5, 0.5]
        weights_2015 = compute_ridge_oof_weights(combo, master_scores, actual_wins, target_year=2015, lam=10.0)
        np.testing.assert_allclose(weights_2015, [0.5, 0.5], atol=1e-6)


if __name__ == "__main__":
    unittest.main()
