"""Unit tests for Kaggle pipeline optimizations (`lgb_normal`, `optimized.py`, `submit.py --config`)."""
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from kaggle_tuning import backtest as B
from kaggle_tuning import features as F
from kaggle_tuning.configs.optimized import CONFIGS as OPT_CONFIGS, OPTIMIZED
from kaggle_tuning.strat_reeval import lgb_member
from kaggle_tuning.submit import CONFIGS as SUBMIT_CONFIGS


def _synthetic_kaggle_data(seed=123):
    rng = np.random.default_rng(seed)
    seasons = [2018, 2019, 2021, 2022, 2023, 2024, 2025]
    teams = list(range(3101, 3121))
    table_rows = []
    tourney_rows = []
    for s in seasons:
        strengths = {t: rng.normal() for t in teams}
        for i, t in enumerate(teams):
            table_rows.append({
                "Season": s, "TeamID": t,
                "seed": float((i % 16) + 1),
                "quality": strengths[t],
                "elo": 1500.0 + 100.0 * strengths[t],
                "net_eff": 10.0 * strengths[t],
                "margin": 8.0 * strengths[t],
                "off_eff": 100.0 + 5.0 * strengths[t],
                "def_eff": 100.0 - 5.0 * strengths[t],
                "efg": 0.50 + 0.02 * strengths[t],
                "opp_efg": 0.50 - 0.02 * strengths[t],
                "tov": 0.18, "opp_tov": 0.18,
                "orb": 0.30, "drb": 0.70,
                "ftr": 0.30, "opp_ftr": 0.30,
                "win": 0.5 + 0.1 * np.tanh(strengths[t]),
                "poss": 68.0,
                "late_margin": 8.0 * strengths[t],
            })
        # Generate 24 tournament games per season
        for _ in range(24):
            t1, t2 = rng.choice(teams, size=2, replace=False)
            margin = float(10.0 * (strengths[t1] - strengths[t2]) + rng.normal(scale=6.0))
            if margin == 0:
                margin = 1.0
            w, l = (t1, t2) if margin > 0 else (t2, t1)
            tourney_rows.append({"Season": s, "T1": int(w), "T2": int(l), "margin": abs(margin)})
            tourney_rows.append({"Season": s, "T1": int(l), "T2": int(w), "margin": -abs(margin)})
    return pd.DataFrame(table_rows), pd.DataFrame(tourney_rows)


class LgbNormalTest(unittest.TestCase):
    def test_symmetry_and_target_season_exclusion(self):
        table, tourney = _synthetic_kaggle_data()
        feats = ["seed", "quality", "elo", "net_eff", "margin", "off_eff", "def_eff"]
        cfg = {"W": feats, "model": "lgb_normal", "lgb": {"n_estimators": 40, "min_child_samples": 10}}

        pairs_fwd = pd.DataFrame({"Season": [2025, 2025, 2025], "T1": [3101, 3102, 3103], "T2": [3104, 3105, 3106]})
        pairs_rev = pairs_fwd.rename(columns={"T1": "T2", "T2": "T1"})

        with mock.patch.object(F, "tourney_games", return_value=tourney):
            with mock.patch.object(B, "test_pairs", return_value=pairs_fwd):
                p_fwd = lgb_member(cfg, "W", 2025, table)
            with mock.patch.object(B, "test_pairs", return_value=pairs_rev):
                p_rev = lgb_member(cfg, "W", 2025, table)

        np.testing.assert_allclose(p_fwd + p_rev, 1.0, atol=1e-6)
        self.assertTrue(np.all((p_fwd >= 0.01) & (p_fwd <= 0.99)))

        # Verify target season (2025) outcomes are strictly excluded from training
        tourney_corrupted = tourney.copy()
        tourney_corrupted.loc[tourney_corrupted.Season == 2025, "margin"] *= -100.0
        with mock.patch.object(F, "tourney_games", return_value=tourney_corrupted):
            with mock.patch.object(B, "test_pairs", return_value=pairs_fwd):
                p_fwd_corrupted = lgb_member(cfg, "W", 2025, table)
        np.testing.assert_allclose(p_fwd, p_fwd_corrupted, atol=1e-12)


class OptimizedConfigAndSubmitTest(unittest.TestCase):
    def test_config_keys_and_fallbacks(self):
        self.assertIn("optimized", OPT_CONFIGS)
        self.assertIn("shrunk", OPT_CONFIGS)
        self.assertIn("women_recommended", OPT_CONFIGS)
        self.assertEqual(SUBMIT_CONFIGS["recommended"], OPTIMIZED)
        self.assertEqual(SUBMIT_CONFIGS["model_only"]["market_w"], {})
        w_models = OPTIMIZED["by_gender"]["W"]["models"]
        self.assertTrue(any(m.get("model") == "lgb_normal" for m, _ in w_models))


if __name__ == "__main__":
    unittest.main()
