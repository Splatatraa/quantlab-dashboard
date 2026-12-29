"""QuantLab V2.9 - Modele ML Walk-Forward de Regime de Crise / Drawdown (Logistique L2 Purgee).

Conformement a PLAN_V29.md :
- Modele : Regression logistique L2 regularisee (scipy.optimize.minimize L-BFGS-B, gradient analytique,
  L2 = 25.0 sur les coefficients beta, intercept non penalise).
- Fenetre expansive avec purge/embargo strict de 21 seances de bourse (s <= decision_idx - 21) :
  la cible y_s utilise les seances [s+1 .. s+21], donc s+21 <= decision_idx -> ZERO fuite future.
- Cible binaire de crise/drawdown :
    y_t = 1 si (rendement futur 21j CW8 < -4 %) OU (volatilite realisee future 21j CW8 > 25 % ann.)
- 8 variables causales strictes (<= t, macro US/BCE strictement <= t-1) :
    1. cw8_vol20      : volatilite realisee 20j de CW8.PA (ann.)
    2. cw8_vol60      : volatilite realisee 60j de CW8.PA (ann.)
    3. cw8_dd252      : drawdown courant de CW8.PA depuis plus haut 252j (<= 0)
    4. cw8_dist_sma200: distance relative CW8.PA vs SMA200
    5. vix_lag1       : ^VIX_{t-1}
    6. vix_chg20_lag1 : variation 20j de ^VIX_{t-1}
    7. yc_slope_lag1  : pente des taux US ^TNX_{t-1} - ^IRX_{t-1}
    8. fx_ret63_lag1  : rendement 63j EUR/USD (BCE_{t-1})
- Regle d'allocation deterministe :
    w_cw8 = clip(1.0 - 1.2 * max(0.0, p_stress - 0.25), 0.25, 1.0)
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize

L2_PENALTY = 25.0
PURGE_DAYS = 21
MIN_TRAIN_SAMPLES = 120
DD_THRESH_21D = -0.04
VOL_THRESH_21D = 0.25

FEATURE_NAMES = [
    "cw8_vol20",
    "cw8_vol60",
    "cw8_dd252",
    "cw8_dist_sma200",
    "vix_lag1",
    "vix_chg20_lag1",
    "yc_slope_lag1",
    "fx_ret63_lag1",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def compute_regime_features_and_target(
    adj_cw8: pd.Series,
    macro_df: pd.DataFrame,
) -> dict:
    """Calcule les 8 variables strictement causales (<= t) et la cible binaire future 21j."""
    s = adj_cw8.astype(float)
    n = len(s)
    daily_ret = s.pct_change()

    vol20 = daily_ret.rolling(20, min_periods=20).std(ddof=1) * math.sqrt(252.0)
    vol60 = daily_ret.rolling(60, min_periods=60).std(ddof=1) * math.sqrt(252.0)
    roll_max252 = s.rolling(252, min_periods=60).max()
    dd252 = s / roll_max252 - 1.0
    sma200 = s.rolling(200, min_periods=60).mean()
    dist_sma200 = s / sma200 - 1.0

    # Macro US/BCE deja alignee strictement < t par collecte_v29.align_causal_macro
    vix_lag1 = macro_df["vix_lag1"].reindex(s.index).astype(float)
    if "vix_chg20_lag1" in macro_df.columns:
        vix_chg20 = macro_df["vix_chg20_lag1"].reindex(s.index).astype(float)
    else:
        vix_chg20 = vix_lag1.pct_change(20)
    yc_slope = macro_df["yc_slope_lag1"].reindex(s.index).astype(float)
    if "fx_ret63_lag1" in macro_df.columns:
        fx_ret63 = macro_df["fx_ret63_lag1"].reindex(s.index).astype(float)
    else:
        fx_ret63 = macro_df["usd_eur_lag1"].reindex(s.index).astype(float).pct_change(63)

    X = np.column_stack(
        [
            vol20.to_numpy(dtype=float),
            vol60.to_numpy(dtype=float),
            dd252.to_numpy(dtype=float),
            dist_sma200.to_numpy(dtype=float),
            vix_lag1.to_numpy(dtype=float),
            vix_chg20.to_numpy(dtype=float),
            yc_slope.to_numpy(dtype=float),
            fx_ret63.to_numpy(dtype=float),
        ]
    )

    # Cible binaire future 21 seances (UNIQUEMENT utilisee pour s <= decision_idx - 21)
    arr_px = s.to_numpy(dtype=float)
    arr_ret = daily_ret.to_numpy(dtype=float)
    y_stress = np.full(n, np.nan, dtype=float)
    fwd_ret21 = np.full(n, np.nan, dtype=float)
    fwd_vol21 = np.full(n, np.nan, dtype=float)

    for t in range(n - PURGE_DAYS):
        r21 = arr_px[t + PURGE_DAYS] / arr_px[t] - 1.0
        window_r = arr_ret[t + 1 : t + PURGE_DAYS + 1]
        if np.isfinite(r21) and np.all(np.isfinite(window_r)):
            v21 = float(np.std(window_r, ddof=1) * math.sqrt(252.0))
            fwd_ret21[t] = r21
            fwd_vol21[t] = v21
            y_stress[t] = 1.0 if (r21 < DD_THRESH_21D or v21 > VOL_THRESH_21D) else 0.0

    return {
        "dates": s.index,
        "X": X,
        "y_stress": y_stress,
        "fwd_ret21": fwd_ret21,
        "fwd_vol21": fwd_vol21,
        "vol20": vol20.to_numpy(dtype=float),
        "vol60": vol60.to_numpy(dtype=float),
        "sma200": s.rolling(200, min_periods=200).mean().to_numpy(dtype=float),
        "feature_names": list(FEATURE_NAMES),
    }


def fit_logistic_l2_purged(
    X: np.ndarray,
    y_stress: np.ndarray,
    decision_idx: int,
    l2_penalty: float = L2_PENALTY,
    purge_days: int = PURGE_DAYS,
    min_train_samples: int = MIN_TRAIN_SAMPLES,
) -> dict | None:
    """Entraine la regression logistique L2 sur s <= decision_idx - purge_days."""
    max_train_idx = decision_idx - purge_days
    if max_train_idx < min_train_samples:
        return None

    X_sub = X[: max_train_idx + 1]
    y_sub = y_stress[: max_train_idx + 1]
    valid = np.all(np.isfinite(X_sub), axis=1) & np.isfinite(y_sub)
    n_valid = int(np.sum(valid))
    if n_valid < min_train_samples:
        return None

    X_tr = X_sub[valid]
    y_tr = y_sub[valid]
    n_features = X_tr.shape[1]

    # Cas degenere (une seule classe dans l'historique d'entrainement)
    pos_rate = float(np.mean(y_tr))
    if pos_rate <= 1e-6 or pos_rate >= 1.0 - 1e-6:
        p_const = float(np.clip(pos_rate, 0.01, 0.99))
        return {
            "decision_idx": int(decision_idx),
            "max_train_idx": int(max_train_idx),
            "n_train": n_valid,
            "pos_rate": round(pos_rate, 4),
            "mean": np.zeros(n_features, dtype=float),
            "std": np.ones(n_features, dtype=float),
            "beta": np.zeros(n_features, dtype=float),
            "intercept": float(math.log(p_const / (1.0 - p_const))),
            "l2_penalty": float(l2_penalty),
            "converged": True,
            "train_logloss": 0.0,
            "train_brier": 0.0,
        }

    mean = np.mean(X_tr, axis=0)
    std = np.std(X_tr, axis=0, ddof=0)
    std = np.where(std > 1e-8, std, 1.0)
    Z = np.clip((X_tr - mean) / std, -5.0, 5.0)

    # Ponderation de classes equilibree standard (class_weight='balanced', somme des poids = n_valid)
    # indispensable car les regimes de crise representent ~10 % des seances.
    w_pos = 0.5 / pos_rate
    w_neg = 0.5 / (1.0 - pos_rate)
    sw = np.where(y_tr > 0.5, w_pos, w_neg)

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        beta = params[:n_features]
        b = params[n_features]
        logits = Z @ beta + b
        loss = float(np.sum(sw * (np.logaddexp(0.0, logits) - y_tr * logits)) + 0.5 * l2_penalty * np.dot(beta, beta))
        probs = _sigmoid(logits)
        diff = sw * (probs - y_tr)
        grad_beta = Z.T @ diff + l2_penalty * beta
        grad_b = float(np.sum(diff))
        grad = np.empty(n_features + 1, dtype=float)
        grad[:n_features] = grad_beta
        grad[n_features] = grad_b
        return loss, grad

    x0 = np.zeros(n_features + 1, dtype=float)

    res = minimize(
        obj_and_grad,
        x0,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-10},
    )
    beta = res.x[:n_features].copy()
    intercept = float(res.x[n_features])
    probs_tr = _sigmoid(Z @ beta + intercept)
    eps = 1e-12
    logloss = float(-np.average(y_tr * np.log(np.clip(probs_tr, eps, 1.0 - eps)) + (1.0 - y_tr) * np.log(np.clip(1.0 - probs_tr, eps, 1.0 - eps)), weights=sw))
    brier = float(np.average((probs_tr - y_tr) ** 2, weights=sw))

    return {
        "decision_idx": int(decision_idx),
        "max_train_idx": int(max_train_idx),
        "n_train": n_valid,
        "pos_rate": round(pos_rate, 4),
        "mean": mean,
        "std": std,
        "beta": beta,
        "intercept": intercept,
        "l2_penalty": float(l2_penalty),
        "converged": bool(res.success),
        "train_logloss": round(logloss, 5),
        "train_brier": round(brier, 5),
    }


def predict_stress_prob(model: dict | None, x_row: np.ndarray) -> float:
    """Predit p_stress(t) en [0, 1] a partir du vecteur causal x_t."""
    if model is None or not np.all(np.isfinite(x_row)):
        return 0.25  # Neutre -> w_cw8 = 1.0 tant que l'historique est insuffisant
    z = np.clip((x_row - model["mean"]) / model["std"], -5.0, 5.0)
    logit = float(np.dot(z, model["beta"]) + model["intercept"])
    return float(_sigmoid(np.array([logit]))[0])


def stress_prob_to_cw8_weight(p_stress: float) -> float:
    """Regle pre-enregistree : w = clip(1.0 - 1.2 * max(0, p_stress - 0.25), 0.25, 1.0)."""
    if not np.isfinite(p_stress):
        return 1.0
    return float(np.clip(1.0 - 1.2 * max(0.0, float(p_stress) - 0.25), 0.25, 1.0))


def walkforward_regime_predictions(
    adj_cw8: pd.Series,
    macro_df: pd.DataFrame,
    decision_indices: list[int],
    l2_penalty: float = L2_PENALTY,
) -> tuple[dict[int, float], list[dict], dict | None]:
    """Execute l'entrainement Walk-Forward purgee aux dates `decision_indices`."""
    feats = compute_regime_features_and_target(adj_cw8, macro_df)
    X = feats["X"]
    y_stress = feats["y_stress"]
    dates = feats["dates"]

    probs: dict[int, float] = {}
    logs: list[dict] = []
    last_model: dict | None = None

    for idx in decision_indices:
        model = fit_logistic_l2_purged(X, y_stress, decision_idx=idx, l2_penalty=l2_penalty)
        p = predict_stress_prob(model, X[idx])
        probs[int(idx)] = p
        if model is not None:
            last_model = model
            logs.append(
                {
                    "decision_idx": int(idx),
                    "decision_date": dates[idx].strftime("%Y-%m-%d"),
                    "max_train_idx": int(model["max_train_idx"]),
                    "max_train_date": dates[model["max_train_idx"]].strftime("%Y-%m-%d"),
                    "n_train": int(model["n_train"]),
                    "pos_rate": float(model["pos_rate"]),
                    "p_stress": round(p, 5),
                    "raw_cw8_weight": round(stress_prob_to_cw8_weight(p), 5),
                    "train_brier": float(model["train_brier"]),
                    "train_logloss": float(model["train_logloss"]),
                    "converged": bool(model["converged"]),
                }
            )
    return probs, logs, last_model
