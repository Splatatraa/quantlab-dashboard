"""QuantLab V4.0 - Moteur Quantitatif Institutionnel Multi-Actifs (Carver + HRP + Vol Target + Position Inertia).

Implemente strictement les briques pre-enregistrees dans PLAN_V40.md (ZERO optimisation OOS) :
1. Moteur de Prevision Multi-Horizons Carver (Carver 2015 ; Moskowitz et al. 2012 ; Hurst et al. 2017) :
   - EWMAC(8,32), EWMAC(16,64), EWMAC(32,128) + Donchian(40) normalises par volatilite 36j,
     scalaires theoriques pre-enregistres (5.30, 3.75, 2.65, 40.0), FDM=1.15, ecretes [0, +20].
   - Porte Ours Crypto (Hard Gate) : si Close_BTC < SMA200_BTC, forecast Crypto = 0.0 immediatement.
2. Hierarchical Risk Parity (Lopez de Prado 2016) :
   - Clustering hierarchique (scipy.cluster.hierarchy.linkage 'single') sur distance de correlation
     d = sqrt(0.5 * (1 - corr)), quasi-diagonalisation et bisection recursive variance inverse
     sur matrice de covariance glissante 126j strictement causale.
   - Plafond Crypto <= 15 % (<= 10 % pour ALLWEATHER_HRP_STATIC).
3. Ciblage de Volatilite 10 % (Moreira & Muir 2017, cap 100 % -> zero levier) +
   Position Inertia 15 % (Carver 2015, reequilibrage hebdomadaire Lundi + controle risque quotidien) +
   Balayage automatique du reliquat vers l'ETF Cash Remunere (SHV sur US-20Y, XEON.DE -0,10 % TER sur EU).
4. Integration de l'ablation Triple-Barrier Meta-Labeling (meta_labeling_v40.py).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

import collecte_v40 as col
import meta_labeling_v40 as ml40

# Constantes pre-enregistrees (PLAN_V40.md)
CARVER_EWMAC_SPANS = ((8, 32, 5.30), (16, 64, 3.75), (32, 128, 2.65))
CARVER_DONCHIAN_WIN = 40
CARVER_DONCHIAN_SCALAR = 40.0
CARVER_FDM = 1.15
CARVER_VOL_SPAN = 36
CARVER_MAX_FORECAST = 20.0
BTC_SMA_GATE_WIN = 200

HRP_COV_WINDOW = 126
TARGET_VOL_ANN = 0.10
POSITION_INERTIA_DEADBAND = 0.15
STATIC_HRP_DEADBAND = 0.10
CRYPTO_CAP_TREND = 0.15
CRYPTO_CAP_STATIC = 0.10
DEADBAND_ABS_FLOOR = 0.01  # Plancher absolu 1 % pre-enregistre (PLAN_V40.md §2.3)
DEFAULT_CRYPTO_TICKERS = frozenset({"BTC-USD", "BTC-EUR", "ETH-EUR"})
DAILY_VOL_BREAKER_MULT = 1.50  # 15 % ann. -> de-risking quotidien immediat
MIN_ORDER_EUR = 1.00
QTY_STEP = 1e-6
TRADING_DAYS_YEAR = 252.0

FEE_PROFILES = {
    "pro_015": {"label": "0,15 % Pro (0,10 % + 0,05 % spread)", "fee_rate": 0.0015, "exec_lag": 1},
    "standard_030": {"label": "0,30 % Standard", "fee_rate": 0.0030, "exec_lag": 1},
    "stress": {"label": "Stress ×2 (0,30 %) + J+2", "fee_rate": 0.0030, "exec_lag": 2},
}

ACTIVE_STRATEGIES = [
    "ALLWEATHER_HRP_STATIC",
    "CARVER_TREND_HRP",
    "CARVER_HRP_META",
    "TREND_EQUAL_RISK",
]

BENCHMARKS_BY_PANEL = {
    "US": ["SPY_BH", "PORTFOLIO_60_40", "SHV_CASH"],
    "EU": ["CW8_BH", "PORTFOLIO_60_40_EUR", "BTC_BH", "XEON_CASH"],
}

ASSET_CLASSES_ORDER = ["Equities", "Gold", "Bonds", "Commodities", "CashYield", "Crypto"]


def _floor_qty(qty: float) -> float:
    if qty <= 0.0 or not math.isfinite(qty):
        return 0.0
    return math.floor(qty / QTY_STEP) * QTY_STEP


def _get_quasi_diag(link: np.ndarray) -> list[int]:
    """Quasi-diagonalisation exacte (Lopez de Prado 2016)."""
    link = link.astype(int)
    sort_ix = pd.Series([link[-1, 0], link[-1, 1]])
    num_items = int(link[-1, 3])
    while sort_ix.max() >= num_items:
        sort_ix.index = range(0, sort_ix.shape[0] * 2, 2)
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link[j, 0]
        df0 = pd.Series(link[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df0]).sort_index()
        sort_ix.index = range(sort_ix.shape[0])
    return [int(x) for x in sort_ix.tolist()]


def _get_cluster_var(cov: np.ndarray, c_items: list[int]) -> float:
    sub = cov[np.ix_(c_items, c_items)]
    diag = np.maximum(np.diag(sub), 1e-12)
    ivp = (1.0 / diag) / np.sum(1.0 / diag)
    return float(ivp @ sub @ ivp)


def _get_rec_bipart(cov: np.ndarray, sort_ix: list[int]) -> np.ndarray:
    """Bisection recursive par variance inverse de cluster (Lopez de Prado 2016)."""
    w = pd.Series(1.0, index=sort_ix, dtype=float)
    clusters = [sort_ix]
    while clusters:
        next_clusters = []
        for c in clusters:
            if len(c) <= 1:
                continue
            mid = len(c) // 2
            c0 = c[:mid]
            c1 = c[mid:]
            v0 = _get_cluster_var(cov, c0)
            v1 = _get_cluster_var(cov, c1)
            alpha = 1.0 - v0 / max(v0 + v1, 1e-16)
            w[c0] *= alpha
            w[c1] *= 1.0 - alpha
            if len(c0) > 1:
                next_clusters.append(c0)
            if len(c1) > 1:
                next_clusters.append(c1)
        clusters = next_clusters
    out = np.zeros(cov.shape[0], dtype=float)
    for idx, val in w.items():
        out[int(idx)] = float(val)
    return out


def enforce_crypto_cap(
    weights: dict[str, float],
    crypto_tickers: set[str] | list[str] | tuple[str, ...],
    crypto_cap: float,
    redistribute_to_non_crypto: bool = True,
) -> dict[str, float]:
    """Plafonne la somme des poids crypto a <= crypto_cap, en preservant w >= 0 et sum(w) <= 1."""
    cset = set(crypto_tickers)
    w = {k: max(0.0, float(v)) for k, v in weights.items()}
    c_sum = sum(v for k, v in w.items() if k in cset)
    if c_sum <= crypto_cap + 1e-12:
        return w

    excess = c_sum - crypto_cap
    scale_c = crypto_cap / max(c_sum, 1e-12)
    for k in list(w.keys()):
        if k in cset:
            w[k] *= scale_c

    if redistribute_to_non_crypto:
        non_c_keys = [k for k in w if k not in cset and w[k] > 0.0]
        non_c_sum = sum(w[k] for k in non_c_keys)
        if non_c_sum > 1e-12:
            for k in non_c_keys:
                w[k] += excess * (w[k] / non_c_sum)
    return w


def hrp_weights(
    cov_df: pd.DataFrame,
    crypto_tickers: set[str] | list[str] | tuple[str, ...] = (),
    crypto_cap: float = CRYPTO_CAP_TREND,
) -> dict[str, float]:
    """Hierarchical Risk Parity (Lopez de Prado 2016) avec plafond crypto <= crypto_cap.

    Invariants garantis :
      - Pour tout actif, w_i >= 0
      - sum(w_crypto) <= crypto_cap
      - Si au moins un actif non-crypto est present : sum(w) == 1.0
    """
    assets = list(cov_df.columns)
    k = len(assets)
    if k == 0:
        return {}
    cset = set(crypto_tickers)
    if k == 1:
        a = assets[0]
        return {a: min(1.0, crypto_cap) if a in cset else 1.0}

    cov = np.asarray(cov_df.to_numpy(dtype=float), dtype=float)
    cov = 0.5 * (cov + cov.T)
    diag = np.diag(cov)
    # Stabilisation numerique minime si variance quasi nulle
    eps_diag = np.where(diag > 1e-10, 0.0, 1e-10)
    cov = cov + np.diag(eps_diag)

    std = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(std, std)
    corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    dist = np.sqrt(np.maximum(0.0, 0.5 * (1.0 - corr)))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="single")
    sort_ix = _get_quasi_diag(link)
    raw_w = _get_rec_bipart(cov, sort_ix)
    raw_w = np.maximum(raw_w, 0.0)
    s_tot = float(np.sum(raw_w))
    if s_tot > 0.0:
        raw_w /= s_tot
    else:
        raw_w = np.full(k, 1.0 / k, dtype=float)

    w_dict = {assets[i]: float(raw_w[i]) for i in range(k)}
    w_dict = enforce_crypto_cap(w_dict, cset, crypto_cap, redistribute_to_non_crypto=True)
    # Normalisation finale si des actifs non-crypto existent
    non_c = [a for a in assets if a not in cset]
    if non_c:
        tot = sum(w_dict.values())
        if tot > 0.0:
            w_dict = {a: v / tot for a, v in w_dict.items()}
            # Re-check strict apres renormalisation
            w_dict = enforce_crypto_cap(w_dict, cset, crypto_cap, redistribute_to_non_crypto=True)
    return w_dict


def precompute_panel_analytics(panel: dict, include_meta: bool = True) -> dict:
    """Pre-calcule de facon 100 % causale :
      - Prix nets de TER (-0,10 %/an sur XEON.DE)
      - Previsions Carver multi-horizons + Porte Ours Crypto (BTC < SMA200)
      - ATR(20), volatilites 20j / 60j, drawdown 126j, correlation moyenne 60j
      - Features de regime (5) & probabilites Triple-Barrier Meta-Labeling
    """
    dates = panel["dates"]
    n_days = len(dates)
    cfg = panel["config"]
    risky = panel["risky_tickers"]
    crypto_set = set(panel["crypto_tickers"])
    cash_sym = panel["cash_symbol"]
    btc_sym = panel["btc_symbol"]

    # Copie des prix + application TER conservateur annuel sur l'ETF Cash (ex. XEON.DE -0,10 %/an)
    open_df = panel["open"].copy()
    high_df = panel["high"].copy()
    low_df = panel["low"].copy()
    close_df = panel["close"].copy()
    ter_ann = float(cfg.get("cash_ter_drag_annual", 0.0))
    if ter_ann > 0.0 and cash_sym in close_df.columns:
        t_idx = np.arange(n_days, dtype=float)
        drag_curve = (1.0 - ter_ann) ** (t_idx / TRADING_DAYS_YEAR)
        for df_p in (open_df, high_df, low_df, close_df):
            df_p[cash_sym] = df_p[cash_sym].to_numpy(dtype=float) * drag_curve

    # Rendements journaliers causaux (sur close_df)
    ret_df = close_df.pct_change(fill_method=None)

    # Porte Ours Crypto : strictement separee de la periode de pre-cotation (< 200 seances)
    btc_close = close_df[btc_sym]
    btc_sma200 = btc_close.rolling(BTC_SMA_GATE_WIN, min_periods=BTC_SMA_GATE_WIN).mean()
    btc_elig = panel["eligible"][btc_sym]
    # 1) Pre-cotation / chauffe (< 200 seances reelles de BTC)
    btc_ineligible = (~btc_elig) | btc_sma200.isna()
    # 2) Porte Ours Crypto ACTIVE : UNIQUEMENT lorsque BTC est eligible ET BTC < SMA200
    btc_bear_gate = btc_elig & btc_sma200.notna() & (btc_close < btc_sma200)
    # 3) Masque global de blocage crypto (pre-cotation OU porte ours active => forecast = 0.0)
    crypto_blocked = btc_ineligible | btc_bear_gate

    forecasts_df = pd.DataFrame(0.0, index=dates, columns=risky, dtype=float)
    raw_forecasts_df = pd.DataFrame(0.0, index=dates, columns=risky, dtype=float)
    atr20_df = pd.DataFrame(np.nan, index=dates, columns=risky, dtype=float)
    vol20_df = pd.DataFrame(np.nan, index=dates, columns=risky, dtype=float)
    vol60_df = pd.DataFrame(np.nan, index=dates, columns=risky, dtype=float)
    dd126_df = pd.DataFrame(np.nan, index=dates, columns=risky, dtype=float)

    for sym in risky:
        c = close_df[sym]
        h = high_df[sym]
        l = low_df[sym]
        r = ret_df[sym]
        elig = panel["eligible"][sym].to_numpy(dtype=bool)

        # Volatilite prix journaliere 36j (EWMA)
        ewm_vol = r.ewm(span=CARVER_VOL_SPAN, min_periods=20, adjust=False).std()
        sigma_px = (c * ewm_vol).clip(lower=1e-8)

        # 3 EWMAC (8/32, 16/64, 32/128)
        comp_list = []
        for fast_s, slow_s, scalar in CARVER_EWMAC_SPANS:
            ema_f = c.ewm(span=fast_s, min_periods=fast_s, adjust=False).mean()
            ema_s = c.ewm(span=slow_s, min_periods=slow_s, adjust=False).mean()
            f_rule = ((ema_f - ema_s) / sigma_px) * scalar
            f_rule = f_rule.clip(lower=0.0, upper=CARVER_MAX_FORECAST).fillna(0.0)
            comp_list.append(f_rule.to_numpy(dtype=float))

        # Donchian 40j normalise [-0.5, +0.5] * 40 -> [-20, +20], ecrete Long-Only [0, +20]
        h40 = h.rolling(CARVER_DONCHIAN_WIN, min_periods=CARVER_DONCHIAN_WIN).max()
        l40 = l.rolling(CARVER_DONCHIAN_WIN, min_periods=CARVER_DONCHIAN_WIN).min()
        rng40 = (h40 - l40).replace(0.0, np.nan)
        mid40 = 0.5 * (h40 + l40)
        f_don = ((c - mid40) / rng40) * CARVER_DONCHIAN_SCALAR
        f_don = f_don.clip(lower=0.0, upper=CARVER_MAX_FORECAST).fillna(0.0)
        comp_list.append(f_don.to_numpy(dtype=float))

        blend = np.mean(comp_list, axis=0) * CARVER_FDM
        blend = np.clip(blend, 0.0, CARVER_MAX_FORECAST)
        blend = np.where(elig, blend, 0.0)
        raw_forecasts_df[sym] = blend

        # Application immediate de la Porte Ours Crypto (et blocage pre-cotation)
        if sym in crypto_set:
            gated = np.where(crypto_blocked.to_numpy(dtype=bool), 0.0, blend)
            forecasts_df[sym] = gated
        else:
            forecasts_df[sym] = blend

        # ATR(20) causal
        prev_c = c.shift(1)
        tr = pd.concat([(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1).max(axis=1)
        atr20_df[sym] = tr.rolling(20, min_periods=20).mean()

        # Volatilites 20j / 60j & drawdown 126j
        vol20_df[sym] = r.rolling(20, min_periods=20).std() * math.sqrt(TRADING_DAYS_YEAR)
        vol60_df[sym] = r.rolling(60, min_periods=60).std() * math.sqrt(TRADING_DAYS_YEAR)
        peak126 = c.rolling(126, min_periods=20).max()
        dd126_df[sym] = c / peak126 - 1.0

    # Correlation moyenne inter-actifs 60j strictement causale (vectorisee)
    ret_risky_mat = ret_df[risky].to_numpy(dtype=float)
    elig_risky_mat = panel["eligible"][risky].to_numpy(dtype=bool)
    avg_corr_60 = np.full(n_days, np.nan, dtype=float)
    for t in range(59, n_days):
        active_cols = np.where(elig_risky_mat[t])[0]
        if len(active_cols) < 2:
            avg_corr_60[t] = 0.0
            continue
        sub = ret_risky_mat[t - 59 : t + 1, active_cols]
        # Garder colonnes sans NaN sur la fenetre 60j
        good = np.all(np.isfinite(sub), axis=0)
        sub = sub[:, good]
        if sub.shape[1] < 2:
            avg_corr_60[t] = 0.0
            continue
        sd = np.std(sub, axis=0)
        sub = sub[:, sd > 1e-12]
        if sub.shape[1] < 2:
            avg_corr_60[t] = 0.0
            continue
        cmat = np.corrcoef(sub, rowvar=False)
        k_c = cmat.shape[0]
        iu = np.triu_indices(k_c, k=1)
        avg_corr_60[t] = float(np.mean(cmat[iu]))

    # Construction du tenseur de 5 features causales (n_days, n_risky, 5)
    # ^VIX strictement retarde (t-1) pour zero fuite US -> EU
    vix_arr = panel["vix_lag1"].to_numpy(dtype=float)
    n_risky = len(risky)
    feat_tensor = np.full((n_days, n_risky, 5), np.nan, dtype=float)
    for j, sym in enumerate(risky):
        v20 = vol20_df[sym].to_numpy(dtype=float)
        v60 = vol60_df[sym].to_numpy(dtype=float)
        v_ratio = np.full(n_days, np.nan, dtype=float)
        ok_vr = np.isfinite(v20) & np.isfinite(v60) & (v60 > 1e-6)
        v_ratio[ok_vr] = v20[ok_vr] / v60[ok_vr]
        t_str = forecasts_df[sym].to_numpy(dtype=float) / CARVER_MAX_FORECAST
        dd = dd126_df[sym].to_numpy(dtype=float)
        feat_tensor[:, j, 0] = v_ratio
        feat_tensor[:, j, 1] = avg_corr_60
        feat_tensor[:, j, 2] = vix_arr
        feat_tensor[:, j, 3] = t_str
        feat_tensor[:, j, 4] = dd

    meta_res = None
    if include_meta:
        # Utiliser les prix ajustees (sans modifier la causalite)
        panel_for_meta = {**panel, "open": open_df, "high": high_df, "low": low_df, "close": close_df}
        meta_res = ml40.compute_causal_meta_probabilities(
            panel=panel_for_meta,
            forecasts_df=forecasts_df,
            atr20_df=atr20_df,
            features_tensor=feat_tensor,
        )

    # Pre-calcul de la matrice NumPy des prix pour execution rapide sans surcharge Pandas
    tickers_all = panel["tickers"]
    sym_to_idx = {s: i for i, s in enumerate(tickers_all)}
    open_mat = open_df[tickers_all].to_numpy(dtype=float)
    close_mat = close_df[tickers_all].to_numpy(dtype=float)
    observed_mat = panel["observed"][tickers_all].to_numpy(dtype=bool)
    ret_risky_full = ret_df[risky].to_numpy(dtype=float)
    elig_risky_full = panel["eligible"][risky].to_numpy(dtype=bool)
    forecasts_mat = forecasts_df[risky].to_numpy(dtype=float)
    vol60_mat = vol60_df[risky].to_numpy(dtype=float)
    meta_mult_mat = (
        meta_res["multipliers"][risky].to_numpy(dtype=float)
        if meta_res is not None
        else np.ones((n_days, len(risky)), dtype=float)
    )

    return {
        "panel_id": panel["panel_id"],
        "dates": dates,
        "date_strs": panel["date_strs"],
        "tickers": tickers_all,
        "sym_to_idx": sym_to_idx,
        "open": open_df,
        "high": high_df,
        "low": low_df,
        "close": close_df,
        "open_mat": open_mat,
        "close_mat": close_mat,
        "observed_mat": observed_mat,
        "ret": ret_df,
        "ret_risky_mat": ret_risky_full,
        "elig_risky_mat": elig_risky_full,
        "forecasts_mat": forecasts_mat,
        "vol60_mat": vol60_mat,
        "meta_mult_mat": meta_mult_mat,
        "eligible": panel["eligible"],
        "observed": panel["observed"],
        "btc_close": btc_close,
        "btc_sma200": btc_sma200,
        "btc_eligible": btc_elig & btc_sma200.notna(),
        "btc_ineligible": btc_ineligible,
        "btc_bear_gate": btc_bear_gate,
        "crypto_blocked": crypto_blocked,
        "forecasts": forecasts_df,
        "raw_forecasts": raw_forecasts_df,
        "atr20": atr20_df,
        "vol20": vol20_df,
        "vol60": vol60_df,
        "dd126": dd126_df,
        "avg_corr_60": pd.Series(avg_corr_60, index=dates),
        "features_tensor": feat_tensor,
        "meta": meta_res,
        "hrp_cache": {},
    }


def compute_target_weights_at_day(
    panel: dict,
    precomp: dict,
    t: int,
    strategy: str,
) -> dict[str, float]:
    """Calcule les poids cibles strictement causaux a la cloture du jour t (somme == 1.0)."""
    cfg = panel["config"]
    risky = panel["risky_tickers"]
    crypto_set = set(panel["crypto_tickers"])
    cash_sym = panel["cash_symbol"]

    if strategy in ("SHV_CASH", "XEON_CASH"):
        return {cash_sym: 1.0}
    if strategy in ("SPY_BH", "CW8_BH"):
        return {cfg["bench_eq"]: 1.0}
    if strategy == "BTC_BH":
        return {cfg["btc_symbol"]: 1.0}
    if strategy in ("PORTFOLIO_60_40", "PORTFOLIO_60_40_EUR"):
        return {cfg["bench_eq"]: 0.60, cfg["bench_bond"]: 0.40}

    # Actifs eligibles au jour t ayant une fenetre 126j complete de rendements finis (NumPy rapide + cache causal)
    if t < HRP_COV_WINDOW:
        return {cash_sym: 1.0}

    elig_row = precomp["elig_risky_mat"][t]
    elig_indices = [j for j, ok in enumerate(elig_row) if ok]
    if not elig_indices:
        return {cash_sym: 1.0}

    sub_mat = precomp["ret_risky_mat"][t - HRP_COV_WINDOW + 1 : t + 1, :][:, elig_indices]
    valid_local = [
        k for k in range(len(elig_indices))
        if np.all(np.isfinite(sub_mat[:, k])) and float(np.std(sub_mat[:, k], ddof=1)) > 1e-12
    ]
    if not valid_local:
        return {cash_sym: 1.0}

    valid_j = [elig_indices[k] for k in valid_local]
    valid_cols = [risky[j] for j in valid_j]
    sub_clean = sub_mat[:, valid_local]
    cov_mat = np.cov(sub_clean, rowvar=False, ddof=1)
    if cov_mat.ndim == 0:
        cov_mat = np.array([[float(cov_mat)]], dtype=float)
    cov_df = pd.DataFrame(cov_mat, index=valid_cols, columns=valid_cols)

    def _get_cached_hrp(cap_val: float) -> dict[str, float]:
        ckey = (t, cap_val)
        cached = precomp["hrp_cache"].get(ckey)
        if cached is not None:
            return cached
        res_h = hrp_weights(cov_df, crypto_tickers=crypto_set, crypto_cap=cap_val)
        precomp["hrp_cache"][ckey] = res_h
        return res_h

    if strategy == "ALLWEATHER_HRP_STATIC":
        w_hrp = _get_cached_hrp(CRYPTO_CAP_STATIC)
        tot = sum(w_hrp.values())
        w_out = dict(w_hrp)
        if tot < 1.0 - 1e-9:
            w_out[cash_sym] = max(0.0, 1.0 - tot)
        return w_out

    # Strategies tendancielles (CARVER_TREND_HRP, CARVER_HRP_META, TREND_EQUAL_RISK)
    fc_vec = precomp["forecasts_mat"][t]
    meta_vec = precomp["meta_mult_mat"][t]

    if strategy in ("CARVER_TREND_HRP", "CARVER_HRP_META"):
        # PLAN_V40.md §2.3 exact : w_sig_i = w_hrp_i * (forecast_i / 10.0) (aucun multiplicateur non pre-enregistre)
        w_base = _get_cached_hrp(CRYPTO_CAP_TREND)
        w_risky = {}
        for j, s in zip(valid_j, valid_cols):
            fc = float(fc_vec[j])
            if fc <= 0.0:
                continue
            w_val = w_base[s] * (fc / 10.0)
            if w_val > 0.0:
                w_risky[s] = w_val
    elif strategy == "TREND_EQUAL_RISK":
        # PLAN_V40.md §3 exact : Moskowitz-Ooi-Pedersen (2012) pur — actifs en tendance (forecast > 0)
        # ponderes par 1 / vol_60d sur l'univers eligible (aucun multiplicateur 1.5x / 1.35x)
        v60_vec = precomp["vol60_mat"][t]
        all_inv_vols = {}
        for j, s in zip(valid_j, valid_cols):
            v60 = float(v60_vec[j])
            if np.isfinite(v60) and v60 > 1e-6:
                all_inv_vols[s] = 1.0 / v60
        if not all_inv_vols:
            return {cash_sym: 1.0}
        s_all_iv = sum(all_inv_vols.values())
        w_risky = {}
        for j, s in zip(valid_j, valid_cols):
            if s in all_inv_vols and float(fc_vec[j]) > 0.0:
                w_risky[s] = all_inv_vols[s] / s_all_iv
    else:
        raise ValueError(f"Strategie inconnue : {strategy}")

    if not w_risky:
        return {cash_sym: 1.0}

    # Plafond crypto <= 15 % et somme brute <= 100 % (PLAN_V40.md §2.3)
    w_risky = enforce_crypto_cap(w_risky, crypto_set, CRYPTO_CAP_TREND, redistribute_to_non_crypto=False)
    tot_r = sum(w_risky.values())
    if tot_r > 1.0:
        w_risky = {s: v / tot_r for s, v in w_risky.items()}
        w_risky = enforce_crypto_cap(w_risky, crypto_set, CRYPTO_CAP_TREND, redistribute_to_non_crypto=False)

    # Ciblage de volatilite ex-ante <= TARGET_VOL_ANN (10 % ann., scale = min(1.0, 0.10 / sigma_p), ZERO levier)
    w_vec = np.array([w_risky.get(s, 0.0) for s in valid_cols], dtype=float)
    var_daily = float(w_vec @ cov_mat @ w_vec)
    vol_ann = math.sqrt(max(var_daily, 0.0) * TRADING_DAYS_YEAR)
    vol_scale = min(1.0, TARGET_VOL_ANN / vol_ann) if vol_ann > 1e-6 else 1.0

    w_final = {s: v * vol_scale for s, v in w_risky.items() if v * vol_scale > 1e-6}

    # PLAN_V40.md §2.4 : pour CARVER_HRP_META, appliquer m = clip((p - 0.35)/0.35, 0, 1)
    # directement aux poids cibles de CARVER_TREND_HRP (reliquat balaye vers cash_sym)
    if strategy == "CARVER_HRP_META":
        j_by_sym = {s: j for j, s in zip(valid_j, valid_cols)}
        w_final = {
            s: v * float(meta_vec[j_by_sym[s]])
            for s, v in w_final.items()
            if v * float(meta_vec[j_by_sym[s]]) > 1e-6
        }

    w_final = enforce_crypto_cap(w_final, crypto_set, CRYPTO_CAP_TREND, redistribute_to_non_crypto=False)
    tot_final = sum(w_final.values())
    if tot_final > 1.0:
        w_final = {s: v / tot_final for s, v in w_final.items()}
        tot_final = 1.0

    w_cash = max(0.0, 1.0 - tot_final)
    if w_cash > 1e-6:
        w_final[cash_sym] = w_cash
    return w_final


def _is_week_boundary(dates: pd.DatetimeIndex, t: int) -> bool:
    """True si t est la derniere seance de la semaine (execution Lundi Open[t+1])."""
    if t + 1 >= len(dates):
        return False
    iso_curr = dates[t].isocalendar()
    iso_next = dates[t + 1].isocalendar()
    return (iso_curr.year, iso_curr.week) != (iso_next.year, iso_next.week)


def _is_quarter_boundary(dates: pd.DatetimeIndex, t: int) -> bool:
    if t + 1 >= len(dates):
        return False
    q_curr = (dates[t].year, (dates[t].month - 1) // 3)
    q_next = (dates[t + 1].year, (dates[t + 1].month - 1) // 3)
    return q_curr != q_next


def _is_year_boundary(dates: pd.DatetimeIndex, t: int) -> bool:
    if t + 1 >= len(dates):
        return False
    return dates[t].year != dates[t + 1].year


def _apply_deadband(
    w_curr: dict[str, float],
    w_target: dict[str, float],
    cash_sym: str,
    deadband: float,
    crypto_tickers: set[str] | list[str] | tuple[str, ...] | frozenset[str] = DEFAULT_CRYPTO_TICKERS,
    crypto_cap: float | None = CRYPTO_CAP_TREND,
) -> tuple[dict[str, float], bool]:
    """Position Inertia / Deadband strictement conforme a PLAN_V40.md §2.3 :
    - Declenchement par actif si |w_target - w_curr| > deadband * max(w_target, w_curr)
      ET |w_target - w_curr| > 1 % absolu (ou liquidation totale w_target == 0).
    - Declenchement global si l'ecart L1 global ||w_target - w_curr||_1 > deadband.
    - Respect INCONDITIONNEL du plafond crypto <= crypto_cap meme sur positions derivees.
    Retourne (nouveaux_poids, changed_bool).
    """
    cset = set(crypto_tickers)

    def _finalize(risky_map: dict[str, float], changed: bool) -> tuple[dict[str, float], bool]:
        cleaned = {s: max(0.0, float(v)) for s, v in risky_map.items() if v > 1e-6}
        if crypto_cap is not None and cset:
            c_sum = sum(v for k, v in cleaned.items() if k in cset)
            if c_sum > crypto_cap + 1e-9:
                cleaned = enforce_crypto_cap(cleaned, cset, crypto_cap, redistribute_to_non_crypto=False)
                changed = True
        if not changed:
            return dict(w_curr), False
        tot = sum(cleaned.values())
        if tot > 1.0:
            cleaned = {s: v / tot for s, v in cleaned.items()}
            if crypto_cap is not None and cset:
                cleaned = enforce_crypto_cap(cleaned, cset, crypto_cap, redistribute_to_non_crypto=False)
            tot = sum(cleaned.values())
        out = dict(cleaned)
        if 1.0 - tot > 1e-6:
            out[cash_sym] = 1.0 - tot
        return out, True

    if deadband <= 0.0:
        targ_risky = {s: v for s, v in w_target.items() if s != cash_sym and v > 1e-6}
        return _finalize(targ_risky, True)

    all_risky = sorted(set(list(w_curr.keys()) + list(w_target.keys())) - {cash_sym})
    all_keys = set(all_risky) | {cash_sym}
    l1_global = sum(abs(w_target.get(s, 0.0) - w_curr.get(s, 0.0)) for s in all_keys)

    if l1_global > deadband + 1e-12:
        targ_risky = {s: v for s, v in w_target.items() if s != cash_sym and v > 1e-6}
        return _finalize(targ_risky, True)

    new_risky: dict[str, float] = {}
    any_change = False

    for s in all_risky:
        wc = w_curr.get(s, 0.0)
        wt = w_target.get(s, 0.0)
        if wt <= 1e-6:
            if wc > 1e-6:
                any_change = True
            continue
        diff = abs(wt - wc)
        rel_thresh = deadband * max(wt, wc)
        if diff > rel_thresh and diff > DEADBAND_ABS_FLOOR:
            new_risky[s] = wt
            any_change = True
        elif wc > 1e-6:
            new_risky[s] = wc

    return _finalize(new_risky, any_change)


def run_strategy_backtest(
    panel: dict,
    precomp: dict,
    strategy: str,
    start_date: str,
    end_date: str,
    initial_capital: float = 1000.0,
    fee_profile: str = "pro_015",
    deadband_override: float | None = None,
) -> dict:
    """Simule une strategie multi-actifs Long-Only fractionnaire avec causalite stricte.

    - Signal calcule a Close[t] -> execute a Open[t + exec_lag] (J+1 ou J+2 en stress).
    - Reequilibrage hebdomadaire (Lundi) + controle quotidien (Porte Ours Crypto + vol breaker).
    - Aucun levier, aucune vente a decouvert, cash residuel balaye en ETF Cash Remunere (SHV / XEON.DE).
    """
    if fee_profile not in FEE_PROFILES:
        raise ValueError(f"Profil frais inconnu : {fee_profile}")
    fcfg = FEE_PROFILES[fee_profile]
    fee_rate = float(fcfg["fee_rate"])
    exec_lag = int(fcfg["exec_lag"])

    dates = precomp["dates"]
    date_strs = precomp["date_strs"]
    cfg = panel["config"]
    cash_sym = panel["cash_symbol"]
    crypto_set = set(panel["crypto_tickers"])
    meta_map = cfg["meta"]

    # Determination des bornes d'indices
    start_dt = pd.Timestamp(start_date)
    end_dt = pd.Timestamp(end_date)
    mask = (dates >= start_dt) & (dates <= end_dt)
    idx_range = np.where(mask)[0]
    if len(idx_range) == 0:
        raise ValueError(f"Aucune date dans [{start_date}, {end_date}] pour panel {panel['panel_id']}")

    # Pour BTC_BH sur EU, demarrer au plus tot a la premiere cotation reelle de BTC-EUR
    if strategy == "BTC_BH":
        btc_valid = precomp["close"][cfg["btc_symbol"]].notna().to_numpy(dtype=bool)
        idx_range = np.array([i for i in idx_range if btc_valid[i]], dtype=int)
        if len(idx_range) == 0:
            raise ValueError(f"BTC non cote sur [{start_date}, {end_date}]")

    i0 = int(idx_range[0])
    i1 = int(idx_range[-1])

    open_mat = precomp["open_mat"]
    close_mat = precomp["close_mat"]
    observed_mat = precomp["observed_mat"]
    sym_to_idx = precomp["sym_to_idx"]
    btc_bear_arr = precomp["btc_bear_gate"].to_numpy(dtype=bool)
    crypto_blocked_arr = precomp["crypto_blocked"].to_numpy(dtype=bool)

    deadband = (
        deadband_override
        if deadband_override is not None
        else (STATIC_HRP_DEADBAND if strategy == "ALLWEATHER_HRP_STATIC" else POSITION_INERTIA_DEADBAND)
    )
    strat_crypto_cap = CRYPTO_CAP_STATIC if strategy == "ALLWEATHER_HRP_STATIC" else CRYPTO_CAP_TREND

    cash_uninvested = float(initial_capital)
    holdings: dict[str, float] = {}
    avg_cost: dict[str, float] = {}
    entry_dates: dict[str, str] = {}

    # File d'ordres en attente : map exec_idx -> (target_weights, reason)
    pending_rebal: dict[int, tuple[dict[str, float], str]] = {}
    # Ordre differe lorsque certains actifs sont sur une bourse fermee (jour ferie Xetra/Euronext)
    deferred_rebal: tuple[dict[str, float], str, set[str]] | None = None

    nav_list: list[float] = []
    out_dates: list[str] = []
    daily_weights_list: list[dict[str, float]] = []
    daily_class_weights: list[dict[str, float]] = []
    daily_gate_flags: list[bool] = []
    trade_log: list[dict] = []
    closed_trades: list[dict] = []

    total_fees = 0.0
    total_turnover_notional = 0.0
    orders_count = 0
    prev_nav_peak = float(initial_capital)
    nav_history: list[float] = []

    # Initialisation au premier jour i0 : calcul cible causale a i0-1 (si existe) et execution a Open[i0]
    init_sig_idx = max(0, i0 - 1)
    init_w = compute_target_weights_at_day(panel, precomp, init_sig_idx, strategy)
    pending_rebal[i0] = (init_w, "INIT")

    def _portfolio_value_at(px_mat: np.ndarray, idx: int) -> float:
        val = cash_uninvested
        row = px_mat[idx]
        for sym, qty in holdings.items():
            if qty > 0.0:
                px = float(row[sym_to_idx[sym]])
                if math.isfinite(px) and px > 0.0:
                    val += qty * px
        return val

    def _current_weights_at(px_mat: np.ndarray, idx: int) -> dict[str, float]:
        tot = _portfolio_value_at(px_mat, idx)
        if tot <= 1e-12:
            return {}
        out = {}
        row = px_mat[idx]
        for sym, qty in holdings.items():
            if qty > 0.0:
                px = float(row[sym_to_idx[sym]])
                if math.isfinite(px) and px > 0.0:
                    out[sym] = (qty * px) / tot
        return out

    def _execute_rebalance(exec_idx: int, target_w: dict[str, float], reason: str) -> set[str]:
        """Execute les ordres UNIQUEMENT sur les actifs dont la place de cotation est ouverte
        (observed_mat[exec_idx, sym] == True). Retourne l'ensemble des actifs fermes dont l'ordre
        doit etre differe a leur prochaine seance ouverte (zero fill fantome sur jour ferie)."""
        nonlocal cash_uninvested, total_fees, total_turnover_notional, orders_count
        d_iso = date_strs[exec_idx]

        # Normalisation securitaire sum <= 1.0
        clean_w = {s: max(0.0, float(v)) for s, v in target_w.items() if v > 1e-6}
        tot_w = sum(clean_w.values())
        if tot_w > 1.0:
            clean_w = {s: v / tot_w for s, v in clean_w.items()}

        nav_open = _portfolio_value_at(open_mat, exec_idx)
        if nav_open <= 0.0:
            return set()

        # 1. Ventes d'abord pour liberer les especes (strictement Long-Only T+0, places ouvertes uniquement)
        all_syms = sorted(set(list(holdings.keys()) + list(clean_w.keys())))
        open_row = open_mat[exec_idx]
        obs_row = observed_mat[exec_idx]
        sell_list = []
        buy_list = []
        unobserved_needed: set[str] = set()
        for sym in all_syms:
            sidx = sym_to_idx[sym]
            px = float(open_row[sidx])
            if not (math.isfinite(px) and px > 0.0):
                continue
            curr_qty = holdings.get(sym, 0.0)
            curr_val = curr_qty * px
            targ_val = nav_open * clean_w.get(sym, 0.0)
            diff_val = targ_val - curr_val
            needs_sell = (diff_val < 0.0) and (clean_w.get(sym, 0.0) <= 1e-6 or abs(diff_val) >= MIN_ORDER_EUR)
            needs_buy = diff_val >= MIN_ORDER_EUR
            if not bool(obs_row[sidx]):
                if needs_sell or needs_buy:
                    unobserved_needed.add(sym)
                continue
            if needs_sell:
                sell_list.append((sym, px, curr_qty, targ_val, clean_w.get(sym, 0.0) <= 1e-6))
            elif needs_buy:
                buy_list.append((sym, px, diff_val))

        for sym, px, curr_qty, targ_val, is_full_exit in sell_list:
            if is_full_exit:
                sell_qty = curr_qty
            else:
                sell_qty = _floor_qty((curr_qty * px - targ_val) / px)
                sell_qty = min(sell_qty, curr_qty)
            if sell_qty <= 0.0:
                continue
            gross = sell_qty * px
            fee = gross * fee_rate
            proceeds = gross - fee
            cash_uninvested += proceeds
            total_fees += fee
            total_turnover_notional += gross
            orders_count += 1

            cost_px = avg_cost.get(sym, px)
            pnl_net = (px - cost_px) * sell_qty - fee
            trade_log.append({
                "date": d_iso,
                "symbol": sym,
                "asset_class": meta_map[sym]["asset_class"],
                "side": "SELL",
                "qty": round(sell_qty, 6),
                "price": round(px, 4),
                "notional": round(gross, 2),
                "fee": round(fee, 4),
                "reason": reason,
            })
            if sym != cash_sym:
                closed_trades.append({
                    "symbol": sym,
                    "asset_class": meta_map[sym]["asset_class"],
                    "entry_date": entry_dates.get(sym, d_iso),
                    "exit_date": d_iso,
                    "qty": round(sell_qty, 6),
                    "entry_price": round(cost_px, 4),
                    "exit_price": round(px, 4),
                    "fee": round(fee, 4),
                    "net_pnl": round(pnl_net, 2),
                    "reason": reason,
                })

            rem = curr_qty - sell_qty
            if rem <= QTY_STEP:
                holdings.pop(sym, None)
                avg_cost.pop(sym, None)
                entry_dates.pop(sym, None)
            else:
                holdings[sym] = rem

        # 2. Achats (allouer au prorata si le cash disponible apres frais est legerement inferieur)
        if buy_list and cash_uninvested >= MIN_ORDER_EUR:
            total_desired = sum(b[2] for b in buy_list)
            avail_for_gross = cash_uninvested / (1.0 + fee_rate)
            scale_buy = min(1.0, avail_for_gross / max(total_desired, 1e-12))
            for sym, px, desired_val in buy_list:
                alloc_gross = desired_val * scale_buy
                if alloc_gross < MIN_ORDER_EUR:
                    continue
                buy_qty = _floor_qty(alloc_gross / px)
                if buy_qty <= 0.0:
                    continue
                gross = buy_qty * px
                fee = gross * fee_rate
                cost_total = gross + fee
                if cost_total > cash_uninvested + 1e-9:
                    buy_qty = _floor_qty((cash_uninvested / (1.0 + fee_rate)) / px)
                    if buy_qty <= 0.0:
                        continue
                    gross = buy_qty * px
                    fee = gross * fee_rate
                    cost_total = gross + fee
                cash_uninvested = max(0.0, cash_uninvested - cost_total)
                total_fees += fee
                total_turnover_notional += gross
                orders_count += 1

                prev_q = holdings.get(sym, 0.0)
                if prev_q > 0.0:
                    prev_c = avg_cost.get(sym, px)
                    avg_cost[sym] = (prev_q * prev_c + buy_qty * px) / (prev_q + buy_qty)
                else:
                    avg_cost[sym] = px
                    entry_dates[sym] = d_iso
                holdings[sym] = prev_q + buy_qty

                trade_log.append({
                    "date": d_iso,
                    "symbol": sym,
                    "asset_class": meta_map[sym]["asset_class"],
                    "side": "BUY",
                    "qty": round(buy_qty, 6),
                    "price": round(px, 4),
                    "notional": round(gross, 2),
                    "fee": round(fee, 4),
                    "reason": reason,
                })
        return unobserved_needed

    # Boucle temporelle principale
    for t in range(i0, i1 + 1):
        # 1. Executer tout ordre programme pour l'ouverture Open[t] (ou ordre differe de jour ferie)
        if t in pending_rebal:
            targ_w, reason = pending_rebal.pop(t)
            deferred_rebal = None  # un nouvel ordre plus recent remplace tout differe anterieur
            still_closed = _execute_rebalance(t, targ_w, reason)
            if still_closed:
                deferred_rebal = (targ_w, reason, still_closed)
        elif deferred_rebal is not None:
            d_w, d_reason, d_closed = deferred_rebal
            obs_row_t = observed_mat[t]
            if any(bool(obs_row_t[sym_to_idx[s]]) for s in d_closed):
                deferred_rebal = None
                still_closed = _execute_rebalance(t, d_w, d_reason if d_reason.endswith("_DEFERRED") else f"{d_reason}_DEFERRED")
                if still_closed:
                    deferred_rebal = (d_w, d_reason, still_closed)

        # 2. Valorisation a Close[t]
        nav_c = _portfolio_value_at(close_mat, t)
        nav_list.append(nav_c)
        nav_history.append(nav_c)
        out_dates.append(date_strs[t])
        prev_nav_peak = max(prev_nav_peak, nav_c)

        w_curr = _current_weights_at(close_mat, t)
        daily_weights_list.append(w_curr)

        # Agregation par classe d'actifs (le cash non investi compte en CashYield / Cash)
        cls_w = {c: 0.0 for c in ASSET_CLASSES_ORDER}
        for sym, wv in w_curr.items():
            cls_w[meta_map[sym]["asset_class"]] += wv
        uninv_w = max(0.0, cash_uninvested / max(nav_c, 1e-12))
        cls_w["CashYield"] += uninv_w
        daily_class_weights.append(cls_w)
        daily_gate_flags.append(bool(btc_bear_arr[t]))

        # 3. Decision a Close[t] pour execution a Open[t + exec_lag]
        exec_idx = t + exec_lag
        if exec_idx > i1:
            continue

        if strategy in ("SPY_BH", "CW8_BH", "BTC_BH", "SHV_CASH", "XEON_CASH"):
            continue
        elif strategy in ("PORTFOLIO_60_40", "PORTFOLIO_60_40_EUR"):
            if _is_year_boundary(dates, t):
                tw = compute_target_weights_at_day(panel, precomp, t, strategy)
                pending_rebal[exec_idx] = (tw, "ANNUAL_REBAL_60_40")
        elif strategy == "ALLWEATHER_HRP_STATIC":
            if _is_quarter_boundary(dates, t):
                tw_raw = compute_target_weights_at_day(panel, precomp, t, strategy)
                tw_eff, changed = _apply_deadband(
                    w_curr, tw_raw, cash_sym, deadband,
                    crypto_tickers=crypto_set, crypto_cap=strat_crypto_cap,
                )
                if changed:
                    pending_rebal[exec_idx] = (tw_eff, "QUARTERLY_HRP")
        else:
            # Strategies hebdomadaires (CARVER_TREND_HRP, CARVER_HRP_META, TREND_EQUAL_RISK)
            # + Controle risque quotidien (Porte Ours Crypto & Vol/DD Breaker)
            if _is_week_boundary(dates, t):
                tw_raw = compute_target_weights_at_day(panel, precomp, t, strategy)
                tw_eff, changed = _apply_deadband(
                    w_curr, tw_raw, cash_sym, deadband,
                    crypto_tickers=crypto_set, crypto_cap=strat_crypto_cap,
                )
                if changed:
                    pending_rebal[exec_idx] = (tw_eff, "WEEKLY_REBAL")
            else:
                # Controle quotidien 1 : Porte Ours Crypto (liquidation immediate si BTC < SMA200 ou non eligible)
                held_crypto = [s for s in holdings if s in crypto_set and holdings[s] > 0.0]
                if held_crypto and bool(crypto_blocked_arr[t]):
                    tw_cut = dict(w_curr)
                    freed = 0.0
                    for cs in held_crypto:
                        freed += tw_cut.pop(cs, 0.0)
                    tw_cut[cash_sym] = tw_cut.get(cash_sym, 0.0) + freed
                    pending_rebal[exec_idx] = (tw_cut, "DAILY_CRYPTO_BEAR_GATE")
                else:
                    # Controle quotidien 2 : Realized 20d Vol Breaker (> 1.5 x Target Vol)
                    if len(nav_history) >= 21:
                        r20 = np.diff(nav_history[-21:]) / np.maximum(nav_history[-21:-1], 1e-12)
                        rv20 = float(np.std(r20, ddof=1) * math.sqrt(TRADING_DAYS_YEAR))
                        if rv20 > TARGET_VOL_ANN * DAILY_VOL_BREAKER_MULT:
                            risky_sum = sum(v for k, v in w_curr.items() if k != cash_sym)
                            if risky_sum > 0.15:
                                scale_down = min(0.90, TARGET_VOL_ANN / rv20)
                                tw_derisk = {
                                    k: (v * scale_down) for k, v in w_curr.items() if k != cash_sym
                                }
                                tw_derisk[cash_sym] = max(0.0, 1.0 - sum(tw_derisk.values()))
                                pending_rebal[exec_idx] = (tw_derisk, "DAILY_VOL_BREAKER")

    nav_arr = np.asarray(nav_list, dtype=float)
    years = max(len(nav_arr) / TRADING_DAYS_YEAR, 1e-6)
    avg_nav = float(np.mean(nav_arr)) if len(nav_arr) else float(initial_capital)
    # Turnover annualise one-way (0.5 * notional total achete+vendu / avg_nav / annees)
    ann_turnover = (0.5 * total_turnover_notional / max(avg_nav, 1.0)) / years

    # Positions ouvertes a la derniere cloture
    open_positions = []
    last_nav = float(nav_arr[-1]) if len(nav_arr) else float(initial_capital)
    last_close_row = close_mat[i1]
    for sym, qty in sorted(holdings.items()):
        if qty <= QTY_STEP:
            continue
        px = float(last_close_row[sym_to_idx[sym]])
        val = qty * px
        cost_px = avg_cost.get(sym, px)
        pnl_lat = (px - cost_px) * qty
        open_positions.append({
            "symbol": sym,
            "name": meta_map[sym]["name"],
            "asset_class": meta_map[sym]["asset_class"],
            "entry_date": entry_dates.get(sym, out_dates[0]),
            "qty": round(qty, 6),
            "entry_price": round(cost_px, 4),
            "last_close": round(px, 4),
            "value": round(val, 2),
            "weight": round(val / max(last_nav, 1e-12), 4),
            "unrealized_pnl": round(pnl_lat, 2),
        })

    last_cls = daily_class_weights[-1] if daily_class_weights else {c: 0.0 for c in ASSET_CLASSES_ORDER}
    last_cls_round = {c: round(float(last_cls.get(c, 0.0)), 4) for c in ASSET_CLASSES_ORDER}
    date_to_idx = {d: i for i, d in enumerate(date_strs)}
    closed_exchange_fills = sum(
        1 for tr in trade_log if not bool(observed_mat[date_to_idx[tr["date"]], sym_to_idx[tr["symbol"]]])
    )

    return {
        "panel_id": panel["panel_id"],
        "strategy": strategy,
        "start_date": out_dates[0],
        "end_date": out_dates[-1],
        "initial_capital": float(initial_capital),
        "fee_profile": fee_profile,
        "dates": out_dates,
        "nav": nav_arr,
        "final_equity": round(last_nav, 2),
        "total_fees": round(total_fees, 4),
        "orders": int(orders_count),
        "closed_exchange_fills": int(closed_exchange_fills),
        "ann_turnover": round(ann_turnover, 4),
        "daily_weights": daily_weights_list,
        "daily_class_weights": daily_class_weights,
        "last_class_weights": last_cls_round,
        "btc_bear_gate_active_last": bool(daily_gate_flags[-1]) if daily_gate_flags else True,
        "btc_bear_gate_pct_days": round(float(np.mean(daily_gate_flags)), 4) if daily_gate_flags else 0.0,
        "open_positions": open_positions,
        "recent_trades": trade_log[-30:],
        "all_trades_count": len(trade_log),
        "closed_trades": closed_trades,
        "cash_uninvested": round(cash_uninvested, 2),
    }
