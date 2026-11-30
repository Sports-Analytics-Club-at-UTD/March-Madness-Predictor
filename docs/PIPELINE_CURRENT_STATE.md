# Pipeline Current State (Pre-Optimization Baseline)

> **Branch:** `optimization` (branched from `week-5-51` at `ec0a900`, merged with `origin/kaggle-score-tuning` at `8087635` and `origin/t3/reevaluate-strat-67` at `da37c9a`)
> **Date:** 2026-11-30
> **Purpose:** Snapshot of both the **Kaggle March Machine Learning Mania Pipeline** and the **Primary Prediction Pipeline** before any optimization changes are made.

---

## 1. Kaggle Pipeline (`kaggle_tuning/` + Legacy Scripts)

### 1.1 Production Architecture (`kaggle_tuning/submit.py`)
The leak-free Kaggle pipeline lives in `kaggle_tuning/` and evaluates on the 2025/2026 competition metric: **Brier score (MSE)** over the 63 Men's + 63 Women's NCAA tournament games (First Four excluded). All features are strictly cut off at Selection Sunday (`RegularSeason DayNum <= 132`, `Massey RankingDayNum <= 133`, and `NCAATourney` training rows strictly `< target_year`).

The current production configuration in `kaggle_tuning/submit.py` is `configs/women_recommended.py:RECOMMENDED`:
- **Men (`configs/final.py:BASE`):**
  - 50% `logit` (`C=0.1` on `seed`, `quality` with `q_clip=60`, `elo`, `mstr_med`, `mstr_POM`, `net_eff`)
  - 50% `xgb_spline` (`max_depth=2` margin regression + degree-5 `UnivariateSpline` calibration on the 6 base features + 14 box-score/efficiency features)
  - Blended in log-odds space, then blended with pre-deadline `goto_conversion` market probabilities (`market_w=0.85`, `mkt_sharpen=1.2`).
- **Women (`configs/women_recommended.py:WOMEN`):**
  - 50% narrow `logit` (`women_q_alpha=0.1` on `seed`, `quality`, `elo`, `net_eff`)
  - 10% `xgb_spline` (`max_depth=2` on base + 14 box-score features)
  - 40% `women_original` logit (trimmed efficiency, four factors, quality wins, schedule strength; `original_lgb_weight=0`)
  - Blended in log-odds space, blended with `goto_conversion` market (`market_w=0.5`, `mkt_sharpen=1.2`), and post-market sharpened (`sharpen=1.1` in log-odds).

### 1.2 Committed Benchmark Scores (`kaggle_tuning/`)
From `kaggle_tuning/README.md`, `kaggle_tuning/STRATEGY_REEVAL.md`, and `kaggle_tuning/MENS_ALLYEARS.md` (lower Brier is better):

| Config | `hist` (2015–2024 MO) | `hM` | `hW` | `v21–24` (MO) | `2025` (Mkt) | `2026` (Mkt) | `mo25` (MO) | `mo26` (MO) | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `women_recommended` (`submit.py` default) | `0.16422` | `0.18810` | `0.14041` | `0.17516` | `0.10838` | `0.12142` (#34) | `0.11419` | `0.12253` (#56) | Production |
| `combined_WV.2` (`configs/combined.py:BEST`) | — | — | — | — | `0.10797` | `0.12122` | — | — | Unpromoted research |
| `mens_allyears:SHRUNK` (`RECOMMENDED`) | `0.16278` | `0.18603` | — | — | `0.10796` (#10) | `0.12122` (#31) | — | — | Unpromoted research |

*(MO = Model-Only without betting market; Mkt = blended with `goto_conversion` market odds.)*

### 1.3 Findings from `t3/reevaluate-strat-67` (`STRATEGY_REEVAL.md`)
Seven alternatives were tested against `women_recommended` under the strict `<= 0.0005` guard on `hist` and `v21–24`:
1. **Hedge (`strat_hedge`):** Did not beat the reference (`+0.00033` on `hist` with uniform prior; `+0.00031` on 2025/2026 mean with reference prior).
2. **Stacking (`strat_stack`):** Unpenalized logistic stacking improved `hist` (`-0.00076`) and `v21–24` (`-0.00258`), but degraded 2025/2026 (`+0.00205` without sharpening) because history down-weights the women's original logit and shrinks men's temperature (`0.81–0.86`). Ridge-penalized stacking (`stack_ridge`, `lam=63`) passed the guard (`-0.00016` `hist`, `-0.00116` `v21–24`) with `+0.00029` on 2025/2026 mean.
3. **GBM Probability Maps (`xgb_normal`, `xgb_binary`):** `xgb_normal` (Normal CDF $\Phi(\text{margin}/\sigma)$ replacing the degree-5 spline) tied 2025/2026 (`0.11490`) while improving `hist` (`-0.00007`) and `v21–24` (`-0.00018`). `xgb_binary` failed the guard (`+0.00149` on `v21–24`). LightGBM and CatBoost margin models were noted as untested.

### 1.4 Leakage Audit on Legacy Scripts (`backtest_cbbd_kaggle.py`, `kaggle_mania_brackets.py`)
- `backtest_cbbd_kaggle.py` reported Men's OOF Brier `0.13527` (2015–2025), and `kaggle_mania_brackets.py` reported `0.14453`.
- **Audit finding:** Both scripts are **not** directly comparable to `kaggle_tuning/`'s leak-free walk-forward numbers because:
  1. `backtest_cbbd_kaggle.py` reads `data/brackets/<year>/team_seasons.csv` (CBBD end-of-season team stats), which includes postseason NCAA tournament games in team efficiency/margin profiles.
  2. `kaggle_mania_brackets.py` uses Leave-One-Season-Out (LOSO) CV rather than strict forward-in-time walk-forward, and fits `stack_weights` / `sig_xgb` / `sig_ridge` in-sample on the full dataset in its final fit.
- Therefore, all Kaggle optimization work and metric comparisons in this branch use `kaggle_tuning/`'s strictly leak-free walk-forward harness.

---

## 2. Primary Prediction Pipeline (`run_pipeline.py`)

The primary pipeline forecasts team-level NCAA tournament advancement (wins `0..6`) and generates calibrated 63-game bracket-tree probabilities and Max-EV / Leverage brackets across three stages:

### 2.1 Stage 1: Base & Meta Model Training (`models/*.py` + `models.py`)
- **13 active model scripts** (`catboost`, `elasticnet`, `extratrees`, `lasso`, `lasso_extratrees`, `lasso_lgbm`, `lasso_lstm`, `lasso_rf`, `lasso_xg`, `lightgbm`, `rf`, `ridge`, `xg`).
- Trained with rolling walk-forward validation (`Train_*_Val_*`) across 2006–2025 (excluding 2020), outputting per-season predicted tournament wins and `shap_feature_importance.csv`.
- **Existing Scoring Metrics (`model_outputs/GLOBAL_MODEL_METRICS.csv`):** `NDCG`, `Spearman` rank correlation, `MARE` (Mean Absolute Rank Error), and `Overall Rank`.

### 2.2 Stage 2: Combinatorial SHAP Ensemble Evaluation (`combo_eval.py`)
- Evaluates all non-empty combinations of the trained models by blending their SHAP feature weights, scoring teams via z-score dot product, and running a blind 63-game bracket simulation across **19 seasons (2006–2025, 1,247 games)**.
- **Existing Scoring Metrics (`ensemble_bracket_evaluations/TOP_25_BEST_PERFORMING_METRICS.csv`):**
  - Rank 1 ensemble: **`Lasso Rf Meta + Random Forest`** (2 models)
    - `Global_Accuracy`: **`0.7330`** (73.30%)
    - `Global_Per_Game_Confidence`: **`0.7098`**
    - `Global_Per_Bracket_Confidence`: **`0.6809`**
    - `Global_Expected_Points`: **`1247.86`** (10-20-40-80-160-320 scoring)
    - `Global_Blind_Error`: **`0.6299`**
    - `Global_NDCG`: **`0.8685`**
    - `Global_Spearman`: **`0.5365`**
    - `Global_MARE`: **`13.9465`**
    - `Composite_Rank_Score`: **`24.0`**
- **Identified Weakness:** `combo_eval.py --stacking` currently uses `compute_stacking_weights` (`scipy.optimize.nnls`), which fits unregularized weights **in-sample** across all historical seasons simultaneously rather than walk-forward out-of-fold regularized weights.

### 2.3 Stage 3: Monte Carlo Simulation & Bracket Optimization (`shap_monte_carlo.py`, `run_monte_carlo.py`)
- Uses the Rank 1 blended SHAP recipe to compute per-team ensemble z-scores (`_dot_zscore`), calibrates linear win expectations (`calibrate`), resamples stratified residuals (`build_stratified_residuals`), applies out-of-fold Isotonic Regression calibration per round threshold (`k=1..6`), and fits a **pairwise matchup probability model** (`fit_matchup_model`) for 63-game Bracket-Tree Monte Carlo (`simulate_bracket_tree`) and DP Expected Value / Leverage bracket optimization.
- **Current Matchup Model (`shap_monte_carlo.py:fit_matchup_model`):**
  - Uses `LogisticRegression(fit_intercept=False, C=1.0)` on 7 raw, **unstandardized** differentials (`dz`, `dseed`, `d_net`, `d_tov`, `d_reb`, `d_rot`, `d_efg`) evaluated via LOSO CV.
- **Identified Weaknesses & Optimization Opportunities:**
  1. Features have vastly different scales (`dseed` up to ±15, `d_rot` around ±1, `dz` around ±3), so `C=1.0` L2 regularization penalizes features unevenly.
  2. No margin-regression (`Ridge` + Normal CDF $\Phi(\hat{m}/\sigma)$) diversity, even though `data/<year>/tournament_games.csv` contains exact `homePoints` and `awayPoints` and `kaggle_tuning` proved margin-CDF + logistic log-odds blending improves Brier score and calibration.
  3. Only LOSO CV is reported; adding a strict walk-forward (`seasons < target_year`) evaluation alongside LOSO prevents optimistic tuning.
