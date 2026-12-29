"""QuantLab V3.0 - Classifieur Logistique Walk-Forward L2 (Purge / Embargo 7 jours).

Implementation pure NumPy / SciPy (L-BFGS-B), strictement causale :
- Cible binaire : y(s, sym) = 1 si Close[s + 7] / Close[s] - 1 > 0, sinon 0.
- Purge / Embargo strict de 7 jours : pour toute decision au jour t,
  l'entrainement en fenetre croissante utilise UNIQUEMENT les observations
  (s, sym) telles que s <= t - 7 (ainsi Close[s + 7] <= Close[t], ZERO fuite future).
- 10 variables causales strictes (<= t) :
    ret_7d, ret_21d, ret_60d, vol_14d, vol_30d, rsi_14,
    dist_sma50, dist_sma100, dd_90d, btc_trend.
- Penalite L2 figee dans PLAN_V30.md : L2 = 25.0.
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd
from scipy.optimize import minimize

FEATURE_NAMES = [
    "ret_7d",
    "ret_21d",
    "ret_60d",
    "vol_14d",
    "vol_30d",
    "rsi_14",
    "dist_sma50",
    "dist_sma100",
    "dd_90d",
    "btc_trend",
]

HORIZON_DAYS = 7
PURGE_DAYS = 7
L2_PENALTY = 25.0
MIN_TRAIN_SAMPLES = 200
PROB_ENTRY_THRESHOLD = 0.55
PROB_EXIT_THRESHOLD = 0.45
TRADING_DAYS_CRYPTO = 365.0


def compute_rsi_wilder(close: pd.Series, period: int) -> pd.Series:
    """RSI Wilder strictement causal (alpha = 1/period)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss > 0.0, 100.0)
    rsi = rsi.where(~(avg_gain.isna() | avg_loss.isna()), np.nan)
    return rsi


def compute_atr_wilder(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> pd.Series:
    """ATR(14) Wilder strictement causal."""
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def build_causal_ml_panel(dataset: dict) -> dict:
    """Construit le tenseur causal X (T, S, 10) et le label 7j futur y (T, S).

    IMPORTANT : X[t, s, :] ne depend QUE des donnees <= t.
    y[s, sym] depend de Close[s + 7] et ne doit JAMAIS etre utilise pour t < s + 7.
    """
    dates = dataset["dates"]
    symbols = dataset["symbols"]
    closes = dataset["close"]
    eligible = dataset["eligible"]
    T = len(dates)
    S = len(symbols)
    F = len(FEATURE_NAMES)

    X = np.full((T, S, F), np.nan, dtype=float)
    y = np.full((T, S), np.nan, dtype=float)
    elig_arr = np.zeros((T, S), dtype=bool)

    btc_c = closes["BTC-EUR"]
    btc_sma50 = btc_c.rolling(50, min_periods=50).mean()
    btc_trend = (btc_c / btc_sma50 - 1.0).to_numpy(dtype=float)

    for s_idx, sym in enumerate(symbols):
        c = closes[sym]
        daily_ret = c.pct_change(fill_method=None)
        ret_7 = (c / c.shift(7) - 1.0).to_numpy(dtype=float)
        ret_21 = (c / c.shift(21) - 1.0).to_numpy(dtype=float)
        ret_60 = (c / c.shift(60) - 1.0).to_numpy(dtype=float)
        vol_14 = (daily_ret.rolling(14, min_periods=14).std(ddof=1) * math.sqrt(TRADING_DAYS_CRYPTO)).to_numpy(dtype=float)
        vol_30 = (daily_ret.rolling(30, min_periods=30).std(ddof=1) * math.sqrt(TRADING_DAYS_CRYPTO)).to_numpy(dtype=float)
        rsi_14 = (compute_rsi_wilder(c, 14) / 100.0).to_numpy(dtype=float)
        sma50 = c.rolling(50, min_periods=50).mean()
        sma100 = c.rolling(100, min_periods=100).mean()
        dist_50 = (c / sma50 - 1.0).to_numpy(dtype=float)
        dist_100 = (c / sma100 - 1.0).to_numpy(dtype=float)
        roll_max90 = c.rolling(90, min_periods=30).max()
        dd_90 = (c / roll_max90 - 1.0).to_numpy(dtype=float)

        X[:, s_idx, 0] = ret_7
        X[:, s_idx, 1] = ret_21
        X[:, s_idx, 2] = ret_60
        X[:, s_idx, 3] = vol_14
        X[:, s_idx, 4] = vol_30
        X[:, s_idx, 5] = rsi_14
        X[:, s_idx, 6] = dist_50
        X[:, s_idx, 7] = dist_100
        X[:, s_idx, 8] = dd_90
        X[:, s_idx, 9] = btc_trend

        # Cible 7 jours futurs (strictement purgee lors de l'entrainement : s <= t - 7)
        fwd7 = c.shift(-HORIZON_DAYS) / c - 1.0
        fwd7_np = fwd7.to_numpy(dtype=float)
        y_col = np.where(np.isfinite(fwd7_np), (fwd7_np > 0.0).astype(float), np.nan)
        y[:, s_idx] = y_col
        elig_arr[:, s_idx] = eligible[sym].to_numpy(dtype=bool)

    return {
        "dates": dates,
        "symbols": symbols,
        "X": X,
        "y": y,
        "eligible": elig_arr,
    }


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def fit_logistic_l2_purged(
    X: np.ndarray,
    y: np.ndarray,
    eligible: np.ndarray,
    decision_idx: int,
    l2_penalty: float = L2_PENALTY,
    purge_days: int = PURGE_DAYS,
) -> dict:
    """Ajuste une regression logistique L2 sur la fenetre croissante s <= decision_idx - purge_days."""
    max_train_idx = decision_idx - purge_days
    F = X.shape[2]
    if max_train_idx < 0:
        return {
            "fitted": False,
            "decision_idx": int(decision_idx),
            "max_train_idx": int(max_train_idx),
            "n_samples": 0,
            "mean": np.zeros(F, dtype=float),
            "std": np.ones(F, dtype=float),
            "coef": np.zeros(F, dtype=float),
            "intercept": 0.0,
            "brier": 0.25,
            "pos_rate": 0.5,
        }

    X_sub = X[: max_train_idx + 1]  # (t_train, S, F)
    y_sub = y[: max_train_idx + 1]  # (t_train, S)
    el_sub = eligible[: max_train_idx + 1]

    valid = el_sub & np.isfinite(y_sub) & np.all(np.isfinite(X_sub), axis=2)
    X_tr = X_sub[valid]
    y_tr = y_sub[valid]
    n_samples = int(len(y_tr))

    if n_samples < MIN_TRAIN_SAMPLES or len(np.unique(y_tr)) < 2:
        return {
            "fitted": False,
            "decision_idx": int(decision_idx),
            "max_train_idx": int(max_train_idx),
            "n_samples": n_samples,
            "mean": np.zeros(F, dtype=float),
            "std": np.ones(F, dtype=float),
            "coef": np.zeros(F, dtype=float),
            "intercept": 0.0,
            "brier": 0.25,
            "pos_rate": float(np.mean(y_tr)) if n_samples > 0 else 0.5,
        }

    mean = np.mean(X_tr, axis=0)
    std = np.std(X_tr, axis=0, ddof=0)
    std = np.where(std > 1e-8, std, 1.0)
    Z = np.clip((X_tr - mean) / std, -5.0, 5.0)

    def obj_and_grad(params: np.ndarray) -> tuple[float, np.ndarray]:
        w = params[:F]
        b = params[F]
        logits = Z @ w + b
        # log(1 + exp(logits)) - y * logits (numeriquement stable)
        loss_vec = np.logaddexp(0.0, logits) - y_tr * logits
        p = _sigmoid(logits)
        loss = float(np.sum(loss_vec) + 0.5 * l2_penalty * np.dot(w, w))
        diff = p - y_tr
        grad_w = Z.T @ diff + l2_penalty * w
        grad_b = float(np.sum(diff))
        grad = np.empty(F + 1, dtype=float)
        grad[:F] = grad_w
        grad[F] = grad_b
        return loss, grad

    init = np.zeros(F + 1, dtype=float)
    res = minimize(
        obj_and_grad,
        init,
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 200, "ftol": 1e-9},
    )
    w_hat = res.x[:F]
    b_hat = float(res.x[F])
    p_hat = _sigmoid(Z @ w_hat + b_hat)
    brier = float(np.mean((p_hat - y_tr) ** 2))

    return {
        "fitted": True,
        "decision_idx": int(decision_idx),
        "max_train_idx": int(max_train_idx),
        "n_samples": n_samples,
        "mean": mean,
        "std": std,
        "coef": w_hat,
        "intercept": b_hat,
        "brier": round(brier, 5),
        "pos_rate": round(float(np.mean(y_tr)), 4),
    }


def predict_proba_day(model: dict, X_day: np.ndarray) -> np.ndarray:
    """Predit p_up pour tous les actifs d'un jour donne (S, F) -> (S,)."""
    S = X_day.shape[0]
    out = np.full(S, np.nan, dtype=float)
    if not model.get("fitted", False):
        return np.full(S, 0.5, dtype=float)
    valid = np.all(np.isfinite(X_day), axis=1)
    if not np.any(valid):
        return out
    Z = np.clip((X_day[valid] - model["mean"]) / model["std"], -5.0, 5.0)
    out[valid] = _sigmoid(Z @ model["coef"] + model["intercept"])
    return out


def compute_walkforward_probabilities(
    panel: dict,
    start_date: str = "2018-12-31",
    l2_penalty: float = L2_PENALTY,
    purge_days: int = PURGE_DAYS,
) -> dict:
    """Calcule les probabilites walk-forward p_up(t, sym) avec re-entrainement hebdomadaire (dimanche).

    Strictement causal : le modele utilise au jour t est entraine sur s <= t_refit - 7 <= t - 7.
    """
    dates = panel["dates"]
    X = panel["X"]
    y = panel["y"]
    eligible = panel["eligible"]
    T, S, _ = X.shape

    start_pos = int(np.searchsorted(dates, pd.Timestamp(start_date)))
    probs = np.full((T, S), np.nan, dtype=float)
    latest_model: dict | None = None
    refit_count = 0

    for t in range(max(0, start_pos), T):
        is_sunday = dates[t].weekday() == 6
        if latest_model is None or is_sunday:
            latest_model = fit_logistic_l2_purged(
                X, y, eligible, decision_idx=t, l2_penalty=l2_penalty, purge_days=purge_days
            )
            refit_count += 1
        probs[t, :] = predict_proba_day(latest_model, X[t])

    # Resume du dernier modele pour transparence UI/rapport
    last_t = T - 1
    last_m = fit_logistic_l2_purged(
        X, y, eligible, decision_idx=last_t, l2_penalty=l2_penalty, purge_days=purge_days
    )
    last_probs = predict_proba_day(last_m, X[last_t])
    max_train_iso = dates[last_m["max_train_idx"]].date().isoformat() if last_m["max_train_idx"] >= 0 else None

    feature_weights = [
        {
            "feature": FEATURE_NAMES[i],
            "beta": round(float(last_m["coef"][i]), 4),
            "train_mean": round(float(last_m["mean"][i]), 4),
            "train_std": round(float(last_m["std"][i]), 4),
        }
        for i in range(len(FEATURE_NAMES))
    ]
    latest_asset_probs = {
        panel["symbols"][s_idx]: (
            round(float(last_probs[s_idx]), 4)
            if (eligible[last_t, s_idx] and np.isfinite(last_probs[s_idx]))
            else None
        )
        for s_idx in range(S)
    }

    return {
        "probs": probs,
        "refit_count": refit_count,
        "latest_summary": {
            "as_of_date": dates[last_t].date().isoformat(),
            "max_train_date_purged": max_train_iso,
            "purge_days": purge_days,
            "l2_penalty": l2_penalty,
            "n_train_samples": last_m["n_samples"],
            "train_brier": last_m["brier"],
            "train_pos_rate": last_m["pos_rate"],
            "intercept": round(float(last_m["intercept"]), 4),
            "feature_weights": feature_weights,
            "latest_probs": latest_asset_probs,
        },
    }
