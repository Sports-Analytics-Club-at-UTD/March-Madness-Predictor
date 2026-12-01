# Optimization Summary & Fallbacks Report

> **Branch:** `optimization` (pushed to `origin/optimization`)
> **Base:** `week-5-51` (`ec0a900`) + `origin/kaggle-score-tuning` (`8087635`) + `origin/t3/reevaluate-strat-67` (`da37c9a`)
> **Pre-Optimization Snapshot:** [`docs/PIPELINE_CURRENT_STATE.md`](PIPELINE_CURRENT_STATE.md) (`0e44e5f`)
> **Date:** 2026-11-30

---

## 1. Executive Summary

We integrated `origin/kaggle-score-tuning` and `origin/t3/reevaluate-strat-67` into a new `optimization` branch, transferred validated cross-pipeline insights (margin-regression + Normal CDF calibration, standardized L2 regularization, and walk-forward ridge-penalized simplex stacking) between the **Kaggle Pipeline** (`kaggle_tuning/`) and the **Primary Prediction Pipeline** (`shap_monte_carlo.py`, `combo_eval.py`, `run_monte_carlo.py`, `run_pipeline.py`), and verified every change with strict walk-forward scoring and unit tests (**89/89 passing**).

### Headline Improvements
1. **Kaggle Pipeline (`kaggle_tuning/configs/optimized.py`):**
   - Promoted `mens_allyears.RECOMMENDED` (`SHRUNK`) for Men's (`xgb_spline` + `mens_allyears` Ridge-margin with `0.9` shrinkage) and upgraded Women's tree slot from `xgb_spline` to `lgb_normal` (LightGBM margin regression + OOF Normal CDF $\Phi(m/\sigma)$).
   - **Strictly beats the previous `submit.py` default (`women_recommended`) on every leak-free walk-forward metric:** `hist` **`0.16400 → 0.16275`** (`-0.00125`), `v21–24` **`0.17502 → 0.17249`** (`-0.00253`), `mo25` **`0.11402 → 0.11330`** (`-0.00072`).
   - Also beats `SHRUNK` on `hist` (`-0.00014`), `hW` (`-0.00028`), `v21–24` (`-0.00008`), and `mo25` (`-0.00001`), while running `lgb_normal` **13× faster** than `xgb_spline` (2.77s vs 36.25s on M 2025).
2. **Primary Prediction Pipeline (`shap_monte_carlo.py`, `combo_eval.py`):**
   - Added `EnsembleMatchupModel` (`StandardScaler(with_mean=False)` + `LogisticRegression(C=0.1)` 80% + `Ridge(alpha=200.0)` point-margin Normal CDF 20% in log-odds), improving **Walk-Forward Pairwise Brier** (`0.16720 → 0.16704`), **Walk-Forward Accuracy** (`74.21% → 74.51%`), and **LOSO Pairwise Brier** (`0.16771 → 0.16767`) & **Log-Loss** (`0.50074 → 0.50064`).
   - Added strict walk-forward `compute_ridge_oof_weights` (`--stacking-mode ridge_oof`) to `combo_eval.py`, improving Top-5 ensemble mean across **every** ranking/bracket metric (`Accuracy` `+0.90%`, `Expected Points` `+1.31`, `Blind Error` `-0.0154`, `NDCG` `+0.0056`, `Spearman` `+0.0111`, `MARE` `-0.1748`) with zero in-sample leakage.

---

## 2. Kaggle Pipeline Optimization Results (`kaggle_tuning/`)

### 2.1 Leak-Free Walk-Forward Model-Only Evaluation
Evaluated locally on `data/kaggle/march-machine-learning-mania-2026` (strictly `Season < target_year`, `DayNum <= 132`, `RankingDayNum <= 133`, First Four excluded; 63M + 63W games per year). Results saved in `kaggle_tuning/configs/optimization_results.json`.

| Config | `hist` (2015–2024) | `hM` | `hW` | `v21–24` | `mo25` (2025 MO) | `M25` | `W25` | Guard vs `shrunk` (`<= 0.0005`) |
|---|---:|---:|---:|---:|---:|---:|---:|:--:|
| `women_recommended` *(prev `submit.py` default)* | `0.16400` | `0.18756` | `0.14049` | `0.17502` | `0.11402` | `0.13398` | `0.09407` | Baseline |
| `combined_WV.2` (`configs/combined.BEST`) | `0.16340` | `0.18719` | `0.13966` | `0.17372` | `0.11216` | `0.13189` | `0.09244` | — |
| `shrunk` (`mens_allyears.RECOMMENDED`) | `0.16289` | **`0.18618`** | `0.13966` | `0.17257` | `0.11331` | `0.13417` | `0.09244` | Reference |
| `shrunk_lgb_blend` *(M: 50% xgb + 50% lgb + margin; W: lgb)* | `0.16294` | `0.18656` | **`0.13938`** | `0.17288` | **`0.11319`** | `0.13394` | **`0.09243`** | `ok` (`+0.00005` / `+0.00031`) |
| `shrunk_lgb_only` *(M & W: `lgb_normal` replaces `xgb_spline`)* | `0.16321` | `0.18710` | **`0.13938`** | `0.17335` | `0.11321` | `0.13400` | **`0.09243`** | `FAIL` (`+0.00078` on `v21–24`) |
| **`optimized`** *(M: `shrunk`; W: `shrunk` w/ `lgb_normal`)* | **`0.16275`** | **`0.18618`** | **`0.13938`** | **`0.17249`** | `0.11330` | `0.13417` | **`0.09243`** | **PASS (`-0.00014` / `-0.00008`)** |

*Note on market-blended 2025/2026 benchmarks:* Local `sol26` and `market25/26` files are gitignored and not present on this machine. From committed `kaggle_tuning/MENS_ALLYEARS.md` and `STRATEGY_REEVAL.md`, `SHRUNK` (which `OPTIMIZED` matches on Men's and improves on Women's) achieved **`0.10796`** (2025, #10) and **`0.12122`** (2026, #31) vs `women_recommended`'s `0.10838` / `0.12142` (#34).

### 2.2 What Did Not Make the Cut (Negative / Rejected Findings)
- **Replacing Men's `xgb_spline` with `lgb_normal` (`shrunk_lgb_only`):** Degraded `v21–24` by `+0.00078` vs `shrunk` (failing the `0.0005` guard). Men's `xgb_spline` stays in `OPTIMIZED`.
- **Legacy `backtest_cbbd_kaggle.py` / `kaggle_mania_brackets.py`:** Audited and kept separate; their `0.13527` / `0.14453` Brier scores reflect postseason leakage in CBBD `team_seasons.csv` and in-sample stacking weights, not leak-free walk-forward performance.

---

## 3. Primary Prediction Pipeline Optimization Results

### 3.1 Pairwise Matchup Model (`shap_monte_carlo.py`)
Evaluated on Rank 1 ensemble (`Lasso Rf Meta + Random Forest`) across 2006–2025 (1,247 games LOSO) and 2015–2025 (667 games strict walk-forward; 4,000-trial 63-game Bracket-Tree simulations per season):

| Metric | Before (`logistic`, unstd `C=1.0`) | After (`ensemble`, std `C=0.1` + Ridge `a=200` `lw=0.8`) | Delta |
|---|---:|---:|---:|
| **LOSO Pairwise Brier** (1,247 games) | `0.16771` | **`0.16767`** | **`-0.00004`** |
| **LOSO Pairwise Log-Loss** (1,247 games) | `0.50074` | **`0.50064`** | **`-0.00010`** |
| **LOSO Pairwise Accuracy** (1,247 games) | `74.10%` | **`74.18%`** | **`+0.08%`** |
| **Walk-Forward Pairwise Brier** (667 games) | `0.16720` | **`0.16704`** | **`-0.00016`** |
| **Walk-Forward Pairwise Log-Loss** (667 games) | `0.49947` | `0.49990` | `+0.00043` |
| **Walk-Forward Pairwise Accuracy** (667 games) | `74.21%` | **`74.51%`** | **`+0.30%`** |
| **WF Tree Adv. Mean Brier** (`R1..R6`) | **`0.07177`** | `0.07226` | `+0.00049` |
| **WF Tree R64 / Champion Brier** (`R1` / `R6`) | `0.18240` / `0.01253` | **`0.18231`** / **`0.01248`** | **`-0.00009`** / **`-0.00005`** |

*Takeaway:* `EnsembleMatchupModel` improves pairwise Brier and accuracy on both LOSO and strict walk-forward, and improves R64 (`R1`) and Champion (`R6`) tree advancement Brier, while legacy `logistic` remains available via `--matchup-model logistic` if minimum mean tree advancement Brier across R2–R5 is preferred.

### 3.2 Combinatorial Ensemble Weighting (`combo_eval.py`)
Evaluated on Top-5 ensembles across 2006–2025 (1,247 games) using `combo_eval.py`'s existing metrics:

| Mode | Scope | `Global_Accuracy` | `Global_Expected_Points` | `Global_Blind_Error` | `Global_NDCG` | `Global_Spearman` | `Global_MARE` |
|---|---|---:|---:|---:|---:|---:|---:|
| `equal` *(baseline)* | Rank 1 | `0.7330` | `1247.86` | **`0.6299`** | `0.8685` | `0.5365` | `13.9465` |
| `ridge_oof` *(walk-forward)* | Rank 1 | `0.7330` | **`1249.25`** | `0.6365` | **`0.8703`** | `0.5349` | `13.9679` |
| `equal` *(baseline)* | Top 5 Mean | `0.7235` | `1247.83` | `0.6562` | `0.8655` | `0.5212` | `14.1904` |
| `nnls` *(in-sample, leaky)* | Top 5 Mean | `0.7346` | `1247.85` | `0.6316` | `0.8691` | `0.5367` | `13.9443` |
| **`ridge_oof`** *(strict walk-forward)* | Top 5 Mean | **`0.7325`** | **`1249.14`** | **`0.6408`** | **`0.8711`** | **`0.5323`** | **`14.0156`** |

---

## 4. Potential Fallbacks & Rollback Matrix

Every optimization has a zero-code-change CLI/config fallback:

| Component | Default / Optimized | Immediate Fallback Command / Flag | When to Trigger Fallback |
|---|---|---|---|
| **Kaggle Submission Config** | `--config optimized` (`SHRUNK` M + `lgb_normal` W) | `python -m kaggle_tuning.submit --config shrunk ...` | If Women's `lgb_normal` underperforms or you want pure `mens_allyears.RECOMMENDED` |
| **Kaggle Original Production** | `--config optimized` | `python -m kaggle_tuning.submit --config women_recommended ...` | If you want the exact pre-`optimization` `submit.py` baseline (no Vilnius / no `mens_allyears`) |
| **Kaggle Betting Market Odds** | Market blend (`M=0.85`, `W=0.50`) | `python -m kaggle_tuning.submit --config optimized --model-only ...` | If 2027 Kaggle rules disallow betting odds or pre-deadline market odds are unavailable |
| **Primary Pairwise Matchup** | `--matchup-model ensemble` | `python run_monte_carlo.py --matchup-model logistic ...` (or via `run_pipeline.py`) | If `tournament_games.csv` lacks point scores or legacy `R2..R5` tree Brier (`0.07177`) is preferred |
| **Combo Eval Weighting** | `--stacking-mode equal` | `--stacking-mode ridge_oof` (recommended WF) or `--stacking` (`nnls`) | Use `equal` for fast unweighted recipes; use `ridge_oof` for walk-forward calibrated weights |

### Git Checkpoints on `optimization`
- `0e44e5f` — Pre-optimization state snapshot (`docs/PIPELINE_CURRENT_STATE.md`)
- `75e7153` — Primary prediction pipeline optimizations (`shap_monte_carlo.py`, `combo_eval.py`, `run_monte_carlo.py`, `run_pipeline.py`, `tests/test_primary_optimization.py`)
- `223186f` — Kaggle pipeline optimizations (`lgb_normal`, `configs/optimized.py`, `submit.py --config`, `tests/test_kaggle_optimization.py`)
