"""Optimized Kaggle pipeline configuration promoted on the `optimization` branch.

Men: `mens_allyears.RECOMMENDED` (50% xgb_spline + 50% Ridge-margin on q_pool/mstr_worst/conf_quality
with 0.9 model-level temperature shrinkage).
Women: 40% narrow logit (women_q_alpha=0.1) + 10% lgb_normal (LightGBM margin + OOF Normal CDF)
+ 30% women_original logit + 20% vilnius, with 1.1 post-market sharpening.

Fallbacks:
- `SHRUNK`: previous best men's/women's config using `xgb_spline` in women's tree slot.
- `WOMEN_RECOMMENDED`: original `submit.py` production default.
"""
from kaggle_tuning.configs.final import X
from kaggle_tuning.configs.mens_allyears import RECOMMENDED as SHRUNK
from kaggle_tuning.configs.women_recommended import ORIGINAL_LOGIT, RECOMMENDED as WOMEN_RECOMMENDED

V = {"model": "vilnius", "vilnius": {}}
LW = {**SHRUNK["by_gender"]["W"]["models"][0][0]}
W_LGB_NORM = {**X, "model": "lgb_normal"}

OPTIMIZED = {
    **SHRUNK,
    "by_gender": {
        "W": {
            "models": [
                (LW, 0.4),
                (W_LGB_NORM, 0.1),
                (ORIGINAL_LOGIT, 0.3),
                (V, 0.2),
            ]
        }
    },
}

CONFIGS = {
    "optimized": OPTIMIZED,
    "shrunk": SHRUNK,
    "women_recommended": WOMEN_RECOMMENDED,
}
