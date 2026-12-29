"""QuantLab V4.0 - Triple-Barrier Method & Meta-Labeling (Lopez de Prado 2018).

- Modele primaire : signal multi-horizons Carver (forecast > 0).
- Etiquetage Triple-Barriere strictement causal sur fenetre croissante :
    * Barriere haute    : +2,0 x ATR(20)
    * Barriere basse    : -2,0 x ATR(20)
    * Barriere verticale: 20 seances de bourse
- Purge stricte de 20 seances avant toute date de decision t :
    seuls les echantillons s <= t - 20 sont admis a l'entrainement (garantissant s + 20 <= t).
- Meta-modele logistique L2 (L2 = 25,0, NumPy/SciPy L-BFGS-B, standardisation causale)
  sur 5 variables causales de regime :
    1. Ratio de volatilite de l'actif (vol_20d / vol_60d)
    2. Correlation moyenne inter-actifs (60j)
    3. ^VIX strictement retarde (t-1)
    4. Force de tendance Carver normalisee (forecast / 20)
    5. Drawdown de l'actif depuis son plus haut 126j
- Dimensionnement de mise : m = clip((p_success - 0.35) / 0.35, 0.0, 1.0).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRIPLE_BARRIER_UPPER_ATR = 2.0
TRIPLE_BARRIER_LOWER_ATR = 2.0
TRIPLE_BARRIER_VERTICAL_DAYS = 20
META_L2_PENALTY = 25.0
META_MIN_SAMPLES = 150
META_PROB_FLOOR = 0.35
META_PROB_SPAN = 0.35

FEATURE_NAMES = [
    "vol_ratio_20_60",
    "cross_asset_corr_60",
    "vix_lag1",
    "carver_trend_strength",
    "drawdown_126d",
]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_l2_logistic(X: np.ndarray, y: np.ndarray, l2_reg: float = META_L2_PENALTY) -> dict:
    """Regression logistique L2 pure NumPy/SciPy (L-BFGS-B) avec standardisation causale."""
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, d = X_arr.shape
    if n < 20 or len(np.unique(y_arr)) < 2:
        p_base = float(np.clip(np.mean(y_arr) if n > 0 else 0.55, 0.05, 0.95))
        return {
            "mu": np.zeros(d, dtype=float),
            "sd": np.ones(d, dtype=float),
            "coef": np.zeros(d, dtype=float),
            "intercept": math.log(p_base / (1.0 - p_base)),
            "n_samples": int(n),
            "brier": float(np.mean((y_arr - p_base) ** 2)) if n > 0 else 0.25,
            "base_rate": p_base,
        }

    mu = np.mean(X_arr, axis=0)
    sd = np.std(X_arr, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    Xs = np.clip((X_arr - mu) / sd, -6.0, 6.0)

    def _loss_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w = theta[:d]
        b = theta[d]
        z = Xs @ w + b
        p = _sigmoid(z)
        # Log-loss + 0.5 * l2_reg * ||w||^2 (penalite sur w uniquement, pas sur intercept)
        eps = 1e-12
        loss = -np.mean(y_arr * np.log(p + eps) + (1.0 - y_arr) * np.log(1.0 - p + eps)) + 0.5 * (l2_reg / n) * float(np.dot(w, w))
        diff = (p - y_arr) / n
        grad_w = Xs.T @ diff + (l2_reg / n) * w
        grad_b = float(np.sum(diff))
        return float(loss), np.concatenate([grad_w, [grad_b]])

    init = np.zeros(d + 1, dtype=float)
    res = minimize(_loss_and_grad, init, jac=True, method="L-BFGS-B", options={"maxiter": 200})
    w_opt = res.x[:d]
    b_opt = float(res.x[d])
    p_hat = _sigmoid(Xs @ w_opt + b_opt)
    brier = float(np.mean((y_arr - p_hat) ** 2))
    return {
        "mu": mu,
        "sd": sd,
        "coef": w_opt,
        "intercept": b_opt,
        "n_samples": int(n),
        "brier": round(brier, 5),
        "base_rate": round(float(np.mean(y_arr)), 4),
    }


def predict_l2_logistic(model: dict, X: np.ndarray) -> np.ndarray:
    X_arr = np.asarray(X, dtype=float)
    Xs = np.clip((X_arr - model["mu"]) / model["sd"], -6.0, 6.0)
    return _sigmoid(Xs @ model["coef"] + model["intercept"])


def probability_to_bet_multiplier(p: np.ndarray | float) -> np.ndarray | float:
    """Mapping bet-sizing : m = clip((p - 0.35) / 0.35, 0.0, 1.0)."""
    return np.clip((np.asarray(p, dtype=float) - META_PROB_FLOOR) / META_PROB_SPAN, 0.0, 1.0)


def compute_triple_barrier_labels(
    close_arr: np.ndarray,
    high_arr: np.ndarray,
    low_arr: np.ndarray,
    atr20_arr: np.ndarray,
    forecast_arr: np.ndarray,
    eligible_arr: np.ndarray,
    upper_mult: float = TRIPLE_BARRIER_UPPER_ATR,
    lower_mult: float = TRIPLE_BARRIER_LOWER_ATR,
    vertical_days: int = TRIPLE_BARRIER_VERTICAL_DAYS,
) -> tuple[np.ndarray, np.ndarray]:
    """Etiquetage Triple-Barriere (Lopez de Prado 2018) pour une serie d'actif.

    Retourne:
      labels : float array de taille N (1.0, 0.0, ou NaN si inactif / horizon incomplet)
      touch_idx : int array de taille N (-1 si NaN, sinon indice exact de resolution <= s + vertical_days)

    IMPORTANT CAUSALITE :
      A la date de decision t, on n'admet QUE les indices s <= t - vertical_days,
      garantissant touch_idx[s] <= s + vertical_days <= t (purge stricte 20 seances).
    """
    n = len(close_arr)
    labels = np.full(n, np.nan, dtype=float)
    touch_idx = np.full(n, -1, dtype=int)

    for s in range(n - vertical_days):
        if not eligible_arr[s]:
            continue
        if not np.isfinite(forecast_arr[s]) or forecast_arr[s] <= 0.0:
            continue
        p0 = close_arr[s]
        atr = atr20_arr[s]
        if not (np.isfinite(p0) and p0 > 0.0 and np.isfinite(atr) and atr > 0.0):
            continue

        upper_px = p0 + upper_mult * atr
        lower_px = max(1e-12, p0 - lower_mult * atr)
        hit = None
        t_hit = s + vertical_days
        for k in range(1, vertical_days + 1):
            idx = s + k
            lo = low_arr[idx]
            hi = high_arr[idx]
            if not (np.isfinite(lo) and np.isfinite(hi)):
                continue
            hit_dn = lo <= lower_px
            hit_up = hi >= upper_px
            if hit_dn and hit_up:
                # Conservateur : si les deux barrieres sont touchees le meme jour, stop prioritaire
                hit = 0.0
                t_hit = idx
                break
            elif hit_dn:
                hit = 0.0
                t_hit = idx
                break
            elif hit_up:
                hit = 1.0
                t_hit = idx
                break

        if hit is None:
            p_end = close_arr[s + vertical_days]
            if np.isfinite(p_end) and p_end > 0.0:
                hit = 1.0 if p_end > p0 else 0.0
            else:
                continue

        labels[s] = hit
        touch_idx[s] = t_hit

    return labels, touch_idx


def compute_causal_meta_probabilities(
    panel: dict,
    forecasts_df: pd.DataFrame,
    atr20_df: pd.DataFrame,
    features_tensor: np.ndarray,
    l2_reg: float = META_L2_PENALTY,
    vertical_days: int = TRIPLE_BARRIER_VERTICAL_DAYS,
    min_samples: int = META_MIN_SAMPLES,
) -> dict:
    """Entraine un meta-modele logistique L2 causal (purge 20 seances, re-entrainement mensuel)
    et renvoie les probabilites p_success[t, asset] et multiplicateurs m[t, asset].

    features_tensor : shape (n_days, n_risky, 5) strictly causal at index t.
    """
    dates = panel["dates"]
    risky = panel["risky_tickers"]
    n_days = len(dates)
    n_risky = len(risky)

    # 1. Pre-calcul des labels Triple-Barriere (utilises UNIQUEMENT pour s <= t - vertical_days !)
    labels_mat = np.full((n_days, n_risky), np.nan, dtype=float)
    touch_mat = np.full((n_days, n_risky), -1, dtype=int)

    for j, sym in enumerate(risky):
        c_arr = panel["close"][sym].to_numpy(dtype=float)
        h_arr = panel["high"][sym].to_numpy(dtype=float)
        l_arr = panel["low"][sym].to_numpy(dtype=float)
        a_arr = atr20_df[sym].to_numpy(dtype=float)
        f_arr = forecasts_df[sym].to_numpy(dtype=float)
        e_arr = panel["eligible"][sym].to_numpy(dtype=bool)
        lbl, tch = compute_triple_barrier_labels(
            c_arr, h_arr, l_arr, a_arr, f_arr, e_arr,
            upper_mult=TRIPLE_BARRIER_UPPER_ATR,
            lower_mult=TRIPLE_BARRIER_LOWER_ATR,
            vertical_days=vertical_days,
        )
        labels_mat[:, j] = lbl
        touch_mat[:, j] = tch

    # Masque des echantillons valides (toutes features finies + label fini)
    feat_finite = np.all(np.isfinite(features_tensor), axis=2)
    valid_sample_mat = feat_finite & np.isfinite(labels_mat)

    probs_mat = np.full((n_days, n_risky), 0.70, dtype=float)  # neutre m=1.0 avant chauffe suffisante
    mult_mat = np.ones((n_days, n_risky), dtype=float)

    current_model: dict | None = None
    last_train_month: tuple[int, int] | None = None
    last_max_train_date = ""
    n_refits = 0

    for t in range(n_days):
        dt = dates[t]
        ym = (dt.year, dt.month)
        max_train_idx = t - vertical_days

        # Re-entrainement mensuel strictement causal (purge 20 seances : s <= t - 20)
        if max_train_idx >= 20 and ym != last_train_month:
            sub_valid = valid_sample_mat[: max_train_idx + 1, :]
            n_avail = int(np.sum(sub_valid))
            if n_avail >= min_samples:
                X_tr = features_tensor[: max_train_idx + 1, :, :][sub_valid]
                y_tr = labels_mat[: max_train_idx + 1, :][sub_valid]
                current_model = fit_l2_logistic(X_tr, y_tr, l2_reg=l2_reg)
                last_train_month = ym
                last_max_train_date = dates[max_train_idx].date().isoformat()
                n_refits += 1

        if current_model is not None:
            for j in range(n_risky):
                if feat_finite[t, j]:
                    p_val = float(predict_l2_logistic(current_model, features_tensor[t, j : j + 1, :])[0])
                    probs_mat[t, j] = p_val
                    mult_mat[t, j] = float(probability_to_bet_multiplier(p_val))
                else:
                    probs_mat[t, j] = 0.50
                    mult_mat[t, j] = float(probability_to_bet_multiplier(0.50))

    probs_df = pd.DataFrame(probs_mat, index=dates, columns=risky)
    mult_df = pd.DataFrame(mult_mat, index=dates, columns=risky)

    latest_probs = {}
    latest_mults = {}
    for sym in risky:
        if bool(panel["eligible"][sym].iloc[-1]):
            latest_probs[sym] = round(float(probs_df[sym].iloc[-1]), 4)
            latest_mults[sym] = round(float(mult_df[sym].iloc[-1]), 4)
        else:
            latest_probs[sym] = None
            latest_mults[sym] = None

    coef_map = {}
    if current_model is not None:
        for fname, cval in zip(FEATURE_NAMES, current_model["coef"]):
            coef_map[fname] = round(float(cval), 4)

    summary = {
        "l2_penalty": l2_reg,
        "purge_days": vertical_days,
        "upper_atr_mult": TRIPLE_BARRIER_UPPER_ATR,
        "lower_atr_mult": TRIPLE_BARRIER_LOWER_ATR,
        "n_refits": n_refits,
        "max_train_date_purged": last_max_train_date,
        "n_train_samples": current_model["n_samples"] if current_model else 0,
        "train_brier": current_model["brier"] if current_model else None,
        "base_hit_rate": current_model["base_rate"] if current_model else None,
        "feature_coefs": coef_map,
        "as_of_date": dates[-1].date().isoformat(),
        "latest_probs": latest_probs,
        "latest_multipliers": latest_mults,
    }

    return {
        "probs": probs_df,
        "multipliers": mult_df,
        "labels": pd.DataFrame(labels_mat, index=dates, columns=risky),
        "touch_idx": pd.DataFrame(touch_mat, index=dates, columns=risky),
        "summary": summary,
    }
