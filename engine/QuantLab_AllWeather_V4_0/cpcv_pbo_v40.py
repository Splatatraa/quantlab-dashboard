"""QuantLab V4.0 - Validation Institutionnelle Anti-Overfitting (CPCV/PBO, Bootstrap, HLZ t-stat, DSR, MinTRL & Causalite).

Conforme strictement a PLAN_V40.md :
- Double panel :
    * US-20Y (19 ans : 2008-2026) : 2008-2011 (GFC+Euro), 2012-2019 (Bull), 2020-2026 (COVID+2022+2026), Complet 2008-2026.
    * EU-UCITS (16 ans : 2011-2026) : 2011-2015 (Euro), 2016-2021 (Expansion+COVID), 2022-2026 (Taux+Bear Crypto 2026), Complet 2011-2026.
- CPCV (Combinatorial Purged Cross-Validation) & PBO (Bailey et al. 2014/2017) :
    * S = 8 blocs contigus egaux -> C(8, 4) = 70 combinaisons IS/OOS avec purge/embargo de 20 seances
      aux frontieres IS/OOS adjacentes.
    * PBO = P(rank_OOS(best_IS) < 0.5) + distribution des 70 logits.
- Batterie statistique complete :
    * Bootstrap circulaire par blocs (block=20, 5 000 tirages, graine 20261229) vs 60/40 ET vs SPY/CW8.
    * Harvey-Liu-Zhu t-stat (seuil > 3,0), Holm-Bonferroni (N=4), White's Reality Check (max-t),
      Deflated Sharpe Ratio (N=4 & N_cumul=30), Minimum Track Record Length (MinTRL en annees).
- Porte de causalite automatisee :
    1) Perturbation de tous les prix & macro > 2022-06-30 => diff exact 0,0 sur forecasts, HRP, meta-probs, NAV <= 2022-06-30.
    2) Perturbation de ^VIX le meme jour t => diff exact 0,0 sur EU-UCITS au jour t.
- Verdict scientifique honnete (jamais de GO argent reel sans validation simultanee de tous les seuils + fenetre live prospective).
"""
from __future__ import annotations

import itertools
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, rankdata, skew

import carver_hrp_v40 as eng
import collecte_v40 as col

ROOT = Path(__file__).resolve().parent
PERF_CSV_PATH = ROOT / "performances_v40.csv"
STATS_CSV_PATH = ROOT / "stats_v40.csv"
VAL_JSON_PATH = ROOT / "validation_v40.json"

BOOTSTRAP_REPS = 5000
BOOTSTRAP_BLOCK = 20
BOOTSTRAP_SEED = 20261229
TRADING_DAYS_YEAR = 252.0
EULER_GAMMA = 0.5772156649015329
N_V40_STRATEGIES = 4
N_CUMUL_ALL_QUANTLAB = 30  # cumul V2.7 -> V4.0 (pre-enregistre)
CPCV_N_BLOCKS = 8
CPCV_PURGE_DAYS = 20
CAUSALITY_CUT_DATE = "2022-06-30"
CAPITALS_LIST = [100.0, 1000.0]
UTC = timezone.utc

WINDOWS_BY_PANEL = {
    "US": [
        {"id": "us_full_2008_2026", "label": "Complet US 19 ans (2008–2026)", "start": "2008-01-02", "end": "2026-12-28"},
        {"id": "us_2008_2011", "label": "Crise GFC & Euro (2008–2011)", "start": "2008-01-02", "end": "2011-12-30"},
        {"id": "us_2012_2019", "label": "Cycle Haussier (2012–2019)", "start": "2012-01-03", "end": "2019-12-31"},
        {"id": "us_2020_2026", "label": "COVID + Krach 2022 + Bear 2026 (2020–2026)", "start": "2020-01-02", "end": "2026-12-28"},
    ],
    "EU": [
        {"id": "eu_full_2011_2026", "label": "Complet EU-UCITS 16 ans (2011–2026)", "start": "2011-01-03", "end": "2026-12-28"},
        {"id": "eu_2011_2015", "label": "Crise Zone Euro (2011–2015)", "start": "2011-01-03", "end": "2015-12-31"},
        {"id": "eu_2016_2021", "label": "Expansion & COVID (2016–2021)", "start": "2016-01-04", "end": "2021-12-31"},
        {"id": "eu_2022_2026", "label": "Choc Taux 2022 & Bear Crypto 2026 (2022–2026)", "start": "2022-01-03", "end": "2026-12-28"},
    ],
}

HIGHLIGHT_YEARS_BY_PANEL = {
    "US": [2008, 2020, 2022, 2026],
    "EU": [2011, 2020, 2022, 2026],
}


def compute_daily_returns(nav: np.ndarray, initial_capital: float) -> np.ndarray:
    nav_arr = np.asarray(nav, dtype=float)
    if len(nav_arr) == 0 or initial_capital <= 0.0:
        return np.array([], dtype=float)
    nav_full = np.concatenate([[float(initial_capital)], nav_arr])
    return nav_full[1:] / np.maximum(nav_full[:-1], 1e-12) - 1.0


def compute_series_metrics(
    nav: np.ndarray,
    initial_capital: float,
    fees: float = 0.0,
    orders: int = 0,
    ann_turnover: float = 0.0,
) -> dict:
    nav_arr = np.asarray(nav, dtype=float)
    if len(nav_arr) < 1 or initial_capital <= 0.0:
        return {
            "final": float(initial_capital),
            "net_return": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": None,
            "sortino": None,
            "max_dd": 0.0,
            "calmar": None,
            "ulcer_index": 0.0,
            "ann_turnover": 0.0,
            "fee_drag_bps_yr": 0.0,
            "orders": 0,
        }

    nav_full = np.concatenate([[float(initial_capital)], nav_arr])
    ret = nav_full[1:] / np.maximum(nav_full[:-1], 1e-12) - 1.0
    n_days = len(ret)
    years = n_days / TRADING_DAYS_YEAR
    final = float(nav_arr[-1])
    net_ret = final / initial_capital - 1.0
    cagr = (final / initial_capital) ** (1.0 / years) - 1.0 if (years > 0.0 and final > 0.0) else -1.0

    std_d = float(np.std(ret, ddof=1)) if n_days > 1 else 0.0
    ann_vol = std_d * math.sqrt(TRADING_DAYS_YEAR)
    mean_d = float(np.mean(ret))
    sharpe = (mean_d / std_d) * math.sqrt(TRADING_DAYS_YEAR) if std_d > 1e-12 else None

    downside = np.minimum(ret, 0.0)
    down_rms = float(np.sqrt(np.mean(downside ** 2)))
    sortino = (mean_d / down_rms) * math.sqrt(TRADING_DAYS_YEAR) if down_rms > 1e-12 else None

    peaks = np.maximum.accumulate(nav_full)
    dd_series = 1.0 - nav_full[1:] / np.where(peaks[1:] > 0.0, peaks[1:], 1.0)
    max_dd = float(np.max(dd_series))
    calmar = (cagr / max_dd) if max_dd > 1e-9 else None
    ulcer_index = float(np.sqrt(np.mean(dd_series ** 2)))

    avg_nav = float(np.mean(nav_arr))
    fee_drag_bps_yr = ((fees / max(avg_nav, 1.0)) / max(years, 1e-6)) * 10000.0

    return {
        "final": round(final, 2),
        "net_return": round(net_ret, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4) if sharpe is not None else None,
        "sortino": round(sortino, 4) if sortino is not None else None,
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4) if calmar is not None else None,
        "ulcer_index": round(ulcer_index, 6),
        "ann_turnover": round(float(ann_turnover), 4),
        "fee_drag_bps_yr": round(fee_drag_bps_yr, 2),
        "orders": int(orders),
    }


def deflated_sharpe_ratio(ret: np.ndarray, n_trials: int) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014)."""
    r = np.asarray(ret, dtype=float)
    T = len(r)
    if T < 10:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    sr_daily = float(np.mean(r) / sd)
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))

    denom_sq = 1.0 - g3 * sr_daily + ((g4 - 1.0) / 4.0) * (sr_daily ** 2)
    denom_sq = max(denom_sq, 1e-6)
    sr_std_hat = math.sqrt(denom_sq / (T - 1))

    if n_trials <= 1:
        sr_star = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / n_trials)
        z2 = norm.ppf(1.0 - 1.0 / (n_trials * math.e))
        sr_star = ((1.0 - EULER_GAMMA) * z1 + EULER_GAMMA * z2) / math.sqrt(T - 1)

    z_stat = (sr_daily - sr_star) / sr_std_hat
    return round(float(norm.cdf(z_stat)), 4)


def min_track_record_length_years(ret: np.ndarray, sr_benchmark_daily: float = 0.0, conf: float = 0.95) -> float | None:
    """Minimum Track Record Length (MinTRL, Bailey & Lopez de Prado 2012) en annees."""
    r = np.asarray(ret, dtype=float)
    T = len(r)
    if T < 10:
        return None
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return None
    sr_daily = float(np.mean(r) / sd)
    if sr_daily <= sr_benchmark_daily + 1e-9:
        return None
    g3 = float(skew(r, bias=False))
    g4 = float(kurtosis(r, fisher=False, bias=False))
    z_a = float(norm.ppf(conf))
    num = 1.0 - g3 * sr_daily + ((g4 - 1.0) / 4.0) * (sr_daily ** 2)
    num = max(num, 1e-6)
    min_days = 1.0 + num * ((z_a / (sr_daily - sr_benchmark_daily)) ** 2)
    return round(float(min_days / TRADING_DAYS_YEAR), 2)


def harvey_liu_zhu_tstat(ret: np.ndarray) -> float:
    """t-statistique de Harvey, Liu & Zhu (2016) : sqrt(T) * mean(r) / std(r) (seuil > 3,0)."""
    r = np.asarray(ret, dtype=float)
    T = len(r)
    if T < 10:
        return 0.0
    sd = float(np.std(r, ddof=1))
    if sd <= 1e-12:
        return 0.0
    return round(float(math.sqrt(T) * np.mean(r) / sd), 3)


def holm_bonferroni(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = p_values[idx] * (m - rank)
        running_max = max(running_max, min(1.0, val))
        adjusted[idx] = round(running_max, 4)
    return adjusted


def _circular_block_indices(n: int, block_len: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(reps, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    return idx.reshape(reps, -1)[:, :n]


def compute_cpcv_pbo(
    return_matrix: np.ndarray,
    strategy_names: list[str],
    n_blocks: int = CPCV_N_BLOCKS,
    purge_days: int = CPCV_PURGE_DAYS,
) -> dict:
    """Combinatorial Purged Cross-Validation (CPCV) & Probability of Backtest Overfitting (PBO).

    Bailey, Borwein, Lopez de Prado & Zhu (2014 / 2017) :
    - Partitionne la matrice T x N en S = 8 blocs contigus egaux.
    - Evalue toutes les C(8, 4) = 70 combinaisons de 4 blocs IS vs 4 blocs OOS.
    - Applique une purge/embargo de 20 seances aux bords de tout bloc IS adjacent a un bloc OOS.
    - Calcule pour chaque split le rang OOS relatif omega_bar du gagnant IS, le logit lambda_c,
      et PBO = P(omega_bar < 0.5).
    """
    M = np.asarray(return_matrix, dtype=float)
    T, N = M.shape
    if n_blocks % 2 != 0 or n_blocks < 4:
        raise ValueError("n_blocks doit etre pair >= 4")
    half = n_blocks // 2
    block_len = T // n_blocks
    if block_len <= purge_days * 2 + 10:
        raise ValueError(f"Historique trop court pour CPCV S={n_blocks}, purge={purge_days}")

    # Decoupage en S blocs contigus egaux
    T_eff = block_len * n_blocks
    M_eff = M[:T_eff, :]
    block_bounds = [(b * block_len, (b + 1) * block_len) for b in range(n_blocks)]

    splits_detail = []
    logits = []
    omega_bars = []
    is_best_sharpes = []
    oos_best_sharpes = []
    winner_counts = {name: 0 for name in strategy_names}

    for is_blocks in itertools.combinations(range(n_blocks), half):
        is_set = set(is_blocks)
        oos_blocks = tuple(b for b in range(n_blocks) if b not in is_set)

        # Indices IS avec purge/embargo de 20 seances aux frontieres adjacentes a un bloc OOS
        is_idx_parts = []
        for b in is_blocks:
            lo, hi = block_bounds[b]
            if (b - 1) in oos_blocks:
                lo += purge_days
            if (b + 1) in oos_blocks:
                hi -= purge_days
            if hi > lo:
                is_idx_parts.append(np.arange(lo, hi, dtype=int))
        is_idx = np.concatenate(is_idx_parts)

        oos_idx = np.concatenate([np.arange(block_bounds[b][0], block_bounds[b][1], dtype=int) for b in oos_blocks])

        R_is = M_eff[is_idx, :]
        R_oos = M_eff[oos_idx, :]

        sd_is = np.std(R_is, axis=0, ddof=1)
        sr_is = np.where(sd_is > 1e-12, np.mean(R_is, axis=0) / np.maximum(sd_is, 1e-12) * math.sqrt(TRADING_DAYS_YEAR), -1e9)

        sd_oos = np.std(R_oos, axis=0, ddof=1)
        sr_oos = np.where(sd_oos > 1e-12, np.mean(R_oos, axis=0) / np.maximum(sd_oos, 1e-12) * math.sqrt(TRADING_DAYS_YEAR), -1e9)

        best_is_idx = int(np.argmax(sr_is))
        winner_counts[strategy_names[best_is_idx]] += 1

        # Rang OOS (1 = pire, N = meilleur) -> omega_bar = rank / (N + 1) strictement dans (0, 1)
        ranks_oos = rankdata(sr_oos, method="average")
        omega = float(ranks_oos[best_is_idx] / (N + 1.0))
        omega = float(np.clip(omega, 1e-6, 1.0 - 1e-6))
        lam = float(math.log(omega / (1.0 - omega)))

        omega_bars.append(omega)
        logits.append(lam)
        is_best_sharpes.append(float(sr_is[best_is_idx]))
        oos_best_sharpes.append(float(sr_oos[best_is_idx]))
        splits_detail.append({
            "is_blocks": list(is_blocks),
            "winner": strategy_names[best_is_idx],
            "is_sharpe": round(float(sr_is[best_is_idx]), 3),
            "oos_sharpe": round(float(sr_oos[best_is_idx]), 3),
            "omega_bar": round(omega, 4),
            "logit": round(lam, 4),
        })

    n_splits = len(splits_detail)
    pbo = float(np.mean(np.array(omega_bars) < 0.5))
    prob_oos_loss = float(np.mean(np.array(oos_best_sharpes) < 0.0))

    return {
        "n_blocks": n_blocks,
        "n_splits": n_splits,
        "purge_days": purge_days,
        "n_strategies": N,
        "strategy_names": list(strategy_names),
        "pbo": round(pbo, 4),
        "prob_oos_loss": round(prob_oos_loss, 4),
        "median_logit": round(float(np.median(logits)), 4),
        "mean_is_sharpe": round(float(np.mean(is_best_sharpes)), 4),
        "mean_oos_sharpe": round(float(np.mean(oos_best_sharpes)), 4),
        "winner_counts": winner_counts,
        "logits": [round(x, 4) for x in logits],
        "is_sharpes": [round(x, 4) for x in is_best_sharpes],
        "oos_sharpes": [round(x, 4) for x in oos_best_sharpes],
    }


def evaluate_bootstrap_battery(
    strat_returns: dict[str, np.ndarray],
    bench_6040_ret: np.ndarray,
    bench_eq_ret: np.ndarray,
    stress_survives_map: dict[str, bool],
    pbo_value: float,
    block_len: int = BOOTSTRAP_BLOCK,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Bootstrap circulaire par blocs (block=20, 5000 reps) vs 60/40 et vs Equity BH +
    Holm-Bonferroni (N=4), White's Reality Check, HLZ t-stat, DSR (N=4 & N=30) et MinTRL."""
    names = list(strat_returns.keys())
    r60 = np.asarray(bench_6040_ret, dtype=float)
    req = np.asarray(bench_eq_ret, dtype=float)
    n = min(len(r60), len(req), *(len(strat_returns[k]) for k in names))
    r60 = r60[:n]
    req = req[:n]
    years = n / TRADING_DAYS_YEAR

    rng = np.random.default_rng(seed)
    boot_idx = _circular_block_indices(n, block_len, reps, rng)

    # Pre-calcul benchmark 60/40 bootstrap (par lots pour memoire bornee)
    def _cagr_from_ret(r_vec: np.ndarray) -> float:
        log_sum = float(np.sum(np.log1p(np.clip(r_vec, -0.999999, None))))
        return math.exp(log_sum / max(years, 1e-6)) - 1.0

    def _sharpe_from_ret(r_vec: np.ndarray) -> float:
        sd = float(np.std(r_vec, ddof=1))
        return float(np.mean(r_vec) / sd * math.sqrt(TRADING_DAYS_YEAR)) if sd > 1e-12 else 0.0

    def _maxdd_from_ret(r_vec: np.ndarray) -> float:
        eq = np.cumprod(1.0 + r_vec)
        pk = np.maximum.accumulate(np.concatenate([[1.0], eq]))[1:]
        return float(np.max(1.0 - eq / np.maximum(pk, 1e-12)))

    cagr_60 = _cagr_from_ret(r60)
    sh_60 = _sharpe_from_ret(r60)
    dd_60 = _maxdd_from_ret(r60)

    cagr_eq = _cagr_from_ret(req)
    sh_eq = _sharpe_from_ret(req)
    dd_eq = _maxdd_from_ret(req)

    # White's Reality Check (max-t bootstrap sur rendement journalier d'exces vs 60/40)
    diff_60_mat = np.column_stack([strat_returns[k][:n] - r60 for k in names])  # n x K
    diff_eq_mat = np.column_stack([strat_returns[k][:n] - req for k in names])  # n x K
    K = len(names)

    # Calcul vectorise par chunks de 500 tirages pour garder RAM < 100 MB
    chunk = 500
    boot_exc_cagr_60 = np.zeros((reps, K), dtype=float)
    boot_exc_cagr_eq = np.zeros((reps, K), dtype=float)
    boot_wrc_max_t_60 = np.zeros(reps, dtype=float)
    boot_wrc_max_t_eq = np.zeros(reps, dtype=float)

    log_r60 = np.log1p(np.clip(r60, -0.999999, None))
    log_req = np.log1p(np.clip(req, -0.999999, None))
    log_s_mat = np.column_stack([np.log1p(np.clip(strat_returns[k][:n], -0.999999, None)) for k in names])

    mean_d60 = np.mean(diff_60_mat, axis=0)
    sd_d60 = np.maximum(np.std(diff_60_mat, axis=0, ddof=1), 1e-12)
    obs_t_60 = math.sqrt(n) * mean_d60 / sd_d60

    mean_deq = np.mean(diff_eq_mat, axis=0)
    sd_deq = np.maximum(np.std(diff_eq_mat, axis=0, ddof=1), 1e-12)
    obs_t_eq = math.sqrt(n) * mean_deq / sd_deq

    centered_d60 = diff_60_mat - mean_d60[None, :]
    centered_deq = diff_eq_mat - mean_deq[None, :]

    for start_r in range(0, reps, chunk):
        end_r = min(reps, start_r + chunk)
        idx_c = boot_idx[start_r:end_r]  # (B, n)
        b_cagr_60 = np.exp(np.sum(log_r60[idx_c], axis=1) / max(years, 1e-6)) - 1.0
        b_cagr_eq = np.exp(np.sum(log_req[idx_c], axis=1) / max(years, 1e-6)) - 1.0

        t_null_60_all = np.zeros((end_r - start_r, K), dtype=float)
        t_null_eq_all = np.zeros((end_r - start_r, K), dtype=float)

        for j in range(K):
            b_cagr_s = np.exp(np.sum(log_s_mat[idx_c, j], axis=1) / max(years, 1e-6)) - 1.0
            boot_exc_cagr_60[start_r:end_r, j] = b_cagr_s - b_cagr_60
            boot_exc_cagr_eq[start_r:end_r, j] = b_cagr_s - b_cagr_eq

            c60 = centered_d60[idx_c, j]
            sd_b60 = np.maximum(np.std(c60, axis=1, ddof=1), 1e-12)
            t_null_60_all[:, j] = math.sqrt(n) * np.mean(c60, axis=1) / sd_b60

            ceq = centered_deq[idx_c, j]
            sd_beq = np.maximum(np.std(ceq, axis=1, ddof=1), 1e-12)
            t_null_eq_all[:, j] = math.sqrt(n) * np.mean(ceq, axis=1) / sd_beq

        boot_wrc_max_t_60[start_r:end_r] = np.max(t_null_60_all, axis=1)
        boot_wrc_max_t_eq[start_r:end_r] = np.max(t_null_eq_all, axis=1)

    obs_max_t_60 = float(np.max(obs_t_60))
    wrc_p_60 = round(float(np.mean(boot_wrc_max_t_60 >= obs_max_t_60)), 4)

    obs_max_t_eq = float(np.max(obs_t_eq))
    wrc_p_eq = round(float(np.mean(boot_wrc_max_t_eq >= obs_max_t_eq)), 4)

    p_raw_60_list = []
    p_raw_eq_list = []
    rows = []

    for j, name in enumerate(names):
        rs = strat_returns[name][:n]
        cagr_s = _cagr_from_ret(rs)
        sh_s = _sharpe_from_ret(rs)
        dd_s = _maxdd_from_ret(rs)

        exc_60 = cagr_s - cagr_60
        ci60_lo, ci60_hi = np.percentile(boot_exc_cagr_60[:, j], [2.5, 97.5])
        p_raw_60 = float(np.mean(boot_exc_cagr_60[:, j] <= 0.0))

        exc_eq = cagr_s - cagr_eq
        cieq_lo, cieq_hi = np.percentile(boot_exc_cagr_eq[:, j], [2.5, 97.5])
        p_raw_eq = float(np.mean(boot_exc_cagr_eq[:, j] <= 0.0))

        p_raw_60_list.append(p_raw_60)
        p_raw_eq_list.append(p_raw_eq)

        hlz_t_abs = harvey_liu_zhu_tstat(rs)
        hlz_t_vs_60 = round(float(obs_t_60[j]), 3)
        dsr_n4 = deflated_sharpe_ratio(rs, N_V40_STRATEGIES)
        dsr_n30 = deflated_sharpe_ratio(rs, N_CUMUL_ALL_QUANTLAB)
        mintrl_yr = min_track_record_length_years(rs)

        rows.append({
            "strategy": name,
            "cagr": round(cagr_s, 6),
            "sharpe": round(sh_s, 4),
            "max_dd": round(dd_s, 6),
            "excess_cagr_vs_6040": round(exc_60, 6),
            "ci95_low_vs_6040": round(float(ci60_lo), 6),
            "ci95_high_vs_6040": round(float(ci60_hi), 6),
            "sharpe_diff_vs_6040": round(sh_s - sh_60, 4),
            "max_dd_diff_vs_6040": round(dd_s - dd_60, 6),
            "p_raw_vs_6040": round(p_raw_60, 4),
            "excess_cagr_vs_eq": round(exc_eq, 6),
            "ci95_low_vs_eq": round(float(cieq_lo), 6),
            "ci95_high_vs_eq": round(float(cieq_hi), 6),
            "sharpe_diff_vs_eq": round(sh_s - sh_eq, 4),
            "max_dd_diff_vs_eq": round(dd_s - dd_eq, 6),
            "p_raw_vs_eq": round(p_raw_eq, 4),
            "hlz_tstat": hlz_t_abs,
            "hlz_tstat_vs_6040": hlz_t_vs_60,
            "dsr_n4": dsr_n4,
            "dsr_n30": dsr_n30,
            "mintrl_years": mintrl_yr,
            "pbo": round(pbo_value, 4),
            "survives_stress": bool(stress_survives_map.get(name, False)),
            "white_rc_p_vs_6040": wrc_p_60,
            "white_rc_p_vs_eq": wrc_p_eq,
        })

    p_holm_60 = holm_bonferroni(p_raw_60_list)
    p_holm_eq = holm_bonferroni(p_raw_eq_list)

    for j, row in enumerate(rows):
        row["p_holm_vs_6040"] = p_holm_60[j]
        row["p_holm_vs_eq"] = p_holm_eq[j]

        # Porte scientifique stricte : tous les seuils doivent passer simultanement
        all_stat_gates = (
            (pbo_value < 0.20)
            and (row["p_holm_vs_6040"] < 0.05)
            and (wrc_p_60 < 0.05)
            and (row["dsr_n30"] > 0.95)
            and (row["hlz_tstat"] > 3.0)
            and row["survives_stress"]
        )
        # Meme si les portes statistiques historiques passent, la fenetre prospective live reste en attente
        if all_stat_gates:
            row["verdict"] = "CANDIDAT_PAPER_LIVE (Fenetre prospective en cours — NO-GO argent reel)"
        elif row["sharpe_diff_vs_6040"] > 0.0 and row["max_dd_diff_vs_6040"] < -0.02 and row["survives_stress"]:
            row["verdict"] = "ROBUSTE_RISQUE_INCONCLUSIF_ALPHA (NO-GO argent reel)"
        else:
            row["verdict"] = "INCONCLUSIF (NO-GO argent reel)"

    return {
        "n_days": n,
        "years": round(years, 2),
        "bench_6040_cagr": round(cagr_60, 6),
        "bench_6040_sharpe": round(sh_60, 4),
        "bench_6040_max_dd": round(dd_60, 6),
        "bench_eq_cagr": round(cagr_eq, 6),
        "bench_eq_sharpe": round(sh_eq, 4),
        "bench_eq_max_dd": round(dd_eq, 6),
        "white_rc_max_t_vs_6040": round(obs_max_t_60, 3),
        "white_rc_p_vs_6040": wrc_p_60,
        "white_rc_max_t_vs_eq": round(obs_max_t_eq, 3),
        "white_rc_p_vs_eq": wrc_p_eq,
        "strategies": rows,
    }


def run_causality_gate(panels: dict[str, dict], precomps: dict[str, dict]) -> dict:
    """Porte automatisee anti-look-ahead (PLAN_V40.md) :
    1) Perturbation de tous les prix & ^VIX strictement > 2022-06-30 => diff exact 0,0 sur
       Carver forecasts, poids HRP, probabilites Triple-Barrier Meta-Model et NAV <= 2022-06-30.
    2) Perturbation de ^VIX le meme jour t sur EU-UCITS => diff exact 0,0 au jour t.
    """
    cut_ts = pd.Timestamp(CAUSALITY_CUT_DATE)
    panel_checks = {}
    all_ok = True

    for pid in ("US", "EU"):
        base_panel = panels[pid]
        base_pre = precomps[pid]
        dates = base_panel["dates"]
        le_mask = np.asarray(dates <= cut_ts, dtype=bool)
        gt_mask = np.asarray(dates > cut_ts, dtype=bool)

        # Copie perturbee apres 2022-06-30 (prix x 1.73 / inversion sur high-low, VIX x 3.5)
        pert_panel = {
            **base_panel,
            "open": base_panel["open"].copy(),
            "high": base_panel["high"].copy(),
            "low": base_panel["low"].copy(),
            "close": base_panel["close"].copy(),
            "vix_lag1": base_panel["vix_lag1"].copy(),
        }
        for df_p in (pert_panel["open"], pert_panel["high"], pert_panel["low"], pert_panel["close"]):
            df_p.iloc[gt_mask] = df_p.iloc[gt_mask] * 1.73 + 5.0
        pert_panel["vix_lag1"].iloc[gt_mask] = pert_panel["vix_lag1"].iloc[gt_mask] * 3.5 + 10.0

        pert_pre = eng.precompute_panel_analytics(pert_panel, include_meta=True)

        # 1. Diff forecasts <= cut_date
        fc_diff = float(np.nanmax(np.abs(
            base_pre["forecasts"].iloc[le_mask].to_numpy(dtype=float)
            - pert_pre["forecasts"].iloc[le_mask].to_numpy(dtype=float)
        )))
        # 2. Diff meta probabilities <= cut_date
        mp_diff = float(np.nanmax(np.abs(
            base_pre["meta"]["probs"].iloc[le_mask].to_numpy(dtype=float)
            - pert_pre["meta"]["probs"].iloc[le_mask].to_numpy(dtype=float)
        )))
        # 3. Diff poids cibles HRP + Meta sur les 3 derniers jours <= cut_date
        le_indices = np.where(le_mask)[0]
        probe_idxs = le_indices[-3:]
        hrp_diff = 0.0
        for ti in probe_idxs:
            for strat in ("CARVER_TREND_HRP", "CARVER_HRP_META"):
                w0 = eng.compute_target_weights_at_day(base_panel, base_pre, int(ti), strat)
                w1 = eng.compute_target_weights_at_day(pert_panel, pert_pre, int(ti), strat)
                for k in set(list(w0.keys()) + list(w1.keys())):
                    hrp_diff = max(hrp_diff, abs(w0.get(k, 0.0) - w1.get(k, 0.0)))

        # 4. Diff NAVs backtest <= cut_date (CARVER_TREND_HRP & CARVER_HRP_META)
        s_dt = "2008-01-02" if pid == "US" else "2011-01-03"
        nav_diff = 0.0
        for strat in ("CARVER_TREND_HRP", "CARVER_HRP_META"):
            r0 = eng.run_strategy_backtest(base_panel, base_pre, strat, s_dt, "2026-12-28", 1000.0, "pro_015")
            r1 = eng.run_strategy_backtest(pert_panel, pert_pre, strat, s_dt, "2026-12-28", 1000.0, "pro_015")
            n_le = sum(1 for d in r0["dates"] if d <= CAUSALITY_CUT_DATE)
            d_max = float(np.max(np.abs(r0["nav"][:n_le] - r1["nav"][:n_le])))
            nav_diff = max(nav_diff, d_max)

        ok_p = (fc_diff == 0.0) and (mp_diff == 0.0) and (hrp_diff == 0.0) and (nav_diff == 0.0)
        all_ok &= ok_p
        panel_checks[pid] = {
            "cut_date": CAUSALITY_CUT_DATE,
            "forecast_max_diff": fc_diff,
            "meta_prob_max_diff": mp_diff,
            "hrp_weights_max_diff": hrp_diff,
            "nav_max_diff": nav_diff,
            "passed": ok_p,
        }

    # Test specifique decalage US -> EU : perturber ^VIX brut sur la date exacte t_probe
    # doit donner diff exact 0,0 sur EU-UCITS au jour t_probe !
    probe_date = "2024-03-15"
    vix_raw = pd.read_csv(col.PRIVE / "VIX.csv")
    vix_pert = vix_raw.copy()
    vix_pert.loc[vix_pert["Date"] == probe_date, "Close"] = 99.99
    eu_panel_vix_pert = col.load_aligned_panel("EU", raw_frames_override={"^VIX": vix_pert})
    eu_pre_vix_pert = eng.precompute_panel_analytics(eu_panel_vix_pert, include_meta=True)

    probe_idx = int(np.where(panels["EU"]["dates"] == pd.Timestamp(probe_date))[0][0])
    vix_lag_diff_same_day = abs(
        float(panels["EU"]["vix_lag1"].iloc[probe_idx]) - float(eu_panel_vix_pert["vix_lag1"].iloc[probe_idx])
    )
    meta_prob_diff_same_day = float(np.max(np.abs(
        precomps["EU"]["meta"]["probs"].iloc[probe_idx].to_numpy(dtype=float)
        - eu_pre_vix_pert["meta"]["probs"].iloc[probe_idx].to_numpy(dtype=float)
    )))
    w_eu_0 = eng.compute_target_weights_at_day(panels["EU"], precomps["EU"], probe_idx, "CARVER_HRP_META")
    w_eu_1 = eng.compute_target_weights_at_day(eu_panel_vix_pert, eu_pre_vix_pert, probe_idx, "CARVER_HRP_META")
    w_eu_diff = max([abs(w_eu_0.get(k, 0.0) - w_eu_1.get(k, 0.0)) for k in set(list(w_eu_0.keys()) + list(w_eu_1.keys()))] or [0.0])
    eu_vix_ok = (vix_lag_diff_same_day == 0.0) and (meta_prob_diff_same_day == 0.0) and (w_eu_diff == 0.0)
    all_ok &= eu_vix_ok

    return {
        "passed": bool(all_ok),
        "cut_date": CAUSALITY_CUT_DATE,
        "panels": panel_checks,
        "eu_same_day_vix_lag_check": {
            "probe_date": probe_date,
            "vix_lag1_diff": vix_lag_diff_same_day,
            "meta_prob_diff": meta_prob_diff_same_day,
            "target_weights_diff": w_eu_diff,
            "passed": eu_vix_ok,
        },
    }


def _downsample_curve(dates: list[str], series_map: dict[str, list[float]], max_pts: int = 240) -> dict:
    n = len(dates)
    if n <= max_pts:
        return {"dates": dates, "series": series_map}
    idx = np.unique(np.linspace(0, n - 1, max_pts).round().astype(int))
    return {
        "dates": [dates[i] for i in idx],
        "series": {k: [series_map[k][i] for i in idx] for k in series_map},
    }


def _compute_calendar_year_returns(nav: np.ndarray, dates: list[str], target_years: list[int]) -> dict[str, float | None]:
    out = {}
    dt_idx = pd.to_datetime(dates)
    s = pd.Series(nav, index=dt_idx)
    for yr in target_years:
        sub = s[s.index.year == yr]
        if len(sub) < 2:
            out[str(yr)] = None
            continue
        prev = s[s.index.year < yr]
        start_val = float(prev.iloc[-1]) if len(prev) else float(sub.iloc[0])
        end_val = float(sub.iloc[-1])
        out[str(yr)] = round(end_val / max(start_val, 1e-12) - 1.0, 4)
    return out


def run_full_validation() -> dict:
    col.verify_plan_freeze()
    panels = {pid: col.load_aligned_panel(pid) for pid in ("US", "EU")}
    precomps = {pid: eng.precompute_panel_analytics(panels[pid], include_meta=True) for pid in ("US", "EU")}

    perf_rows: list[dict] = []
    stats_rows: list[dict] = []
    curves_export: dict = {"US": {}, "EU": {}}
    cpcv_export: dict = {}
    stats_export: dict = {"US": {}, "EU": {}}
    ablation_export: dict = {}
    yearly_stress_export: dict = {"US": {}, "EU": {}}
    alloc_history_export: dict = {}
    open_pos_export: dict = {"US": {}, "EU": {}}
    recent_trades_export: dict = {"US": {}, "EU": {}}

    for pid in ("US", "EU"):
        panel = panels[pid]
        pre = precomps[pid]
        all_strats = eng.ACTIVE_STRATEGIES + eng.BENCHMARKS_BY_PANEL[pid]
        full_win = WINDOWS_BY_PANEL[pid][0]

        # Stockage des resultats 1000 EUR pro_015 sur chaque fenetre pour CPCV, bootstrap & yearly stress
        full_ret_active: dict[str, np.ndarray] = {}
        full_res_pro: dict[str, dict] = {}
        win_res_pro1000: dict[str, dict[str, dict]] = {}
        stress_survives_by_win: dict[str, dict[str, bool]] = {}

        for wcfg in WINDOWS_BY_PANEL[pid]:
            wid = wcfg["id"]
            curves_export[pid][wid] = {}
            open_pos_export[pid][wid] = {}
            recent_trades_export[pid][wid] = {}
            stress_survives_by_win[wid] = {}
            win_res_pro1000[wid] = {}

            for cap in CAPITALS_LIST:
                cap_key = str(int(cap))
                curves_export[pid][wid][cap_key] = {}
                open_pos_export[pid][wid][cap_key] = {}
                recent_trades_export[pid][wid][cap_key] = {}

                for fprof in eng.FEE_PROFILES:
                    series_map: dict[str, list[float]] = {}
                    ref_dates: list[str] = []
                    open_pos_export[pid][wid][cap_key][fprof] = {}
                    recent_trades_export[pid][wid][cap_key][fprof] = {}

                    for strat in all_strats:
                        # BTC_BH sur EU n'existe pas sur 2011-2015
                        if strat == "BTC_BH" and wcfg["end"] < "2018-01-01":
                            continue
                        res = eng.run_strategy_backtest(
                            panel=panel,
                            precomp=pre,
                            strategy=strat,
                            start_date=wcfg["start"],
                            end_date=wcfg["end"],
                            initial_capital=cap,
                            fee_profile=fprof,
                        )
                        m = compute_series_metrics(
                            res["nav"], cap, res["total_fees"], res["orders"], res["ann_turnover"]
                        )
                        perf_rows.append({
                            "panel": pid,
                            "window_id": wid,
                            "window_label": wcfg["label"],
                            "start_date": res["start_date"],
                            "end_date": res["end_date"],
                            "capital": int(cap),
                            "fee_profile": fprof,
                            "strategy": strat,
                            "is_active": strat in eng.ACTIVE_STRATEGIES,
                            "final": m["final"],
                            "net_return": m["net_return"],
                            "cagr": m["cagr"],
                            "ann_vol": m["ann_vol"],
                            "sharpe": m["sharpe"],
                            "sortino": m["sortino"],
                            "max_dd": m["max_dd"],
                            "calmar": m["calmar"],
                            "ulcer_index": m["ulcer_index"],
                            "ann_turnover": m["ann_turnover"],
                            "fees": round(res["total_fees"], 2),
                            "fee_drag_bps_yr": m["fee_drag_bps_yr"],
                            "orders": m["orders"],
                            "btc_bear_gate_pct_days": res["btc_bear_gate_pct_days"],
                        })

                        if strat != "BTC_BH":
                            ref_dates = res["dates"]
                            series_map[strat] = [round(float(x), 2) for x in res["nav"]]

                        if strat in eng.ACTIVE_STRATEGIES:
                            open_pos_export[pid][wid][cap_key][fprof][strat] = res["open_positions"]
                            recent_trades_export[pid][wid][cap_key][fprof][strat] = res["recent_trades"]

                        if cap == 1000.0 and fprof == "stress" and strat in eng.ACTIVE_STRATEGIES:
                            stress_survives_by_win[wid][strat] = (m["cagr"] > 0.0 and (m["sharpe"] or 0.0) > 0.30)

                        if cap == 1000.0 and fprof == "pro_015":
                            win_res_pro1000[wid][strat] = res
                            if wid == full_win["id"]:
                                full_res_pro[strat] = res
                                if strat in eng.ACTIVE_STRATEGIES:
                                    full_ret_active[strat] = compute_daily_returns(res["nav"], cap)

                    curves_export[pid][wid][cap_key][fprof] = _downsample_curve(ref_dates, series_map, max_pts=240)

        # 1. CPCV & PBO (S=8 blocs -> 70 splits, purge 20j) sur fenetre complete (1000 EUR/USD, pro_015)
        ret_mat = np.column_stack([full_ret_active[s] for s in eng.ACTIVE_STRATEGIES])
        cpcv_res = compute_cpcv_pbo(ret_mat, eng.ACTIVE_STRATEGIES, n_blocks=CPCV_N_BLOCKS, purge_days=CPCV_PURGE_DAYS)
        cpcv_export[pid] = cpcv_res

        # 2. Batterie statistique par fenetre (1000, pro_015) vs 60/40 et vs SPY/CW8 (reutilisation directe)
        b60_name = "PORTFOLIO_60_40" if pid == "US" else "PORTFOLIO_60_40_EUR"
        beq_name = "SPY_BH" if pid == "US" else "CW8_BH"
        for wcfg in WINDOWS_BY_PANEL[pid]:
            wid = wcfg["id"]
            s_rets = {
                strat: compute_daily_returns(win_res_pro1000[wid][strat]["nav"], 1000.0)
                for strat in eng.ACTIVE_STRATEGIES
            }
            r60 = compute_daily_returns(win_res_pro1000[wid][b60_name]["nav"], 1000.0)
            req = compute_daily_returns(win_res_pro1000[wid][beq_name]["nav"], 1000.0)
            st_obj = evaluate_bootstrap_battery(
                strat_returns=s_rets,
                bench_6040_ret=r60,
                bench_eq_ret=req,
                stress_survives_map=stress_survives_by_win[wid],
                pbo_value=cpcv_res["pbo"],
            )
            stats_export[pid][wid] = st_obj
            for row in st_obj["strategies"]:
                stats_rows.append({"panel": pid, "window_id": wid, **row})

        # 3. Ablation exacte CARVER_HRP_META vs CARVER_TREND_HRP sur fenetre complete
        base_m = compute_series_metrics(
            full_res_pro["CARVER_TREND_HRP"]["nav"], 1000.0,
            full_res_pro["CARVER_TREND_HRP"]["total_fees"],
            full_res_pro["CARVER_TREND_HRP"]["orders"],
            full_res_pro["CARVER_TREND_HRP"]["ann_turnover"],
        )
        meta_m = compute_series_metrics(
            full_res_pro["CARVER_HRP_META"]["nav"], 1000.0,
            full_res_pro["CARVER_HRP_META"]["total_fees"],
            full_res_pro["CARVER_HRP_META"]["orders"],
            full_res_pro["CARVER_HRP_META"]["ann_turnover"],
        )
        ablation_export[pid] = {
            "window_id": full_win["id"],
            "base_strategy": "CARVER_TREND_HRP",
            "meta_strategy": "CARVER_HRP_META",
            "base_metrics": base_m,
            "meta_metrics": meta_m,
            "delta_cagr": round(meta_m["cagr"] - base_m["cagr"], 6),
            "delta_sharpe": round((meta_m["sharpe"] or 0.0) - (base_m["sharpe"] or 0.0), 4),
            "delta_max_dd": round(meta_m["max_dd"] - base_m["max_dd"], 6),
            "delta_calmar": round((meta_m["calmar"] or 0.0) - (base_m["calmar"] or 0.0), 4),
            "delta_turnover": round(meta_m["ann_turnover"] - base_m["ann_turnover"], 4),
            "meta_summary": pre["meta"]["summary"],
        }

        # 4. Annees de stress calendaires (2008, 2020, 2022, 2026)
        hyrs = HIGHLIGHT_YEARS_BY_PANEL[pid]
        for strat, res in full_res_pro.items():
            yearly_stress_export[pid][strat] = _compute_calendar_year_returns(res["nav"], res["dates"], hyrs)

        # 5. Historique d'allocation mensuelle (pour graphiques & dashboard)
        res_cth = full_res_pro["CARVER_TREND_HRP"]
        alloc_dates = []
        alloc_series = {c: [] for c in eng.ASSET_CLASSES_ORDER}
        gate_series = []
        pre_listing_series = []
        # Echantillonnage toutes les ~10 seances (bi-mensuel)
        step_a = max(1, len(res_cth["dates"]) // 220)
        for i in range(0, len(res_cth["dates"]), step_a):
            alloc_dates.append(res_cth["dates"][i])
            cw = res_cth["daily_class_weights"][i]
            for c in eng.ASSET_CLASSES_ORDER:
                alloc_series[c].append(round(float(cw.get(c, 0.0)), 4))
            ts_i = pd.Timestamp(res_cth["dates"][i])
            gate_series.append(bool(pre["btc_bear_gate"].loc[ts_i]))
            pre_listing_series.append(bool(pre["btc_ineligible"].loc[ts_i]))
        if alloc_dates[-1] != res_cth["dates"][-1]:
            alloc_dates.append(res_cth["dates"][-1])
            cw = res_cth["daily_class_weights"][-1]
            for c in eng.ASSET_CLASSES_ORDER:
                alloc_series[c].append(round(float(cw.get(c, 0.0)), 4))
            gate_series.append(bool(pre["btc_bear_gate"].iloc[-1]))
            pre_listing_series.append(bool(pre["btc_ineligible"].iloc[-1]))
        alloc_history_export[pid] = {
            "dates": alloc_dates,
            "classes": alloc_series,
            "btc_bear_gate": gate_series,
            "btc_pre_listing": pre_listing_series,
            "last_class_weights": res_cth["last_class_weights"],
            "btc_bear_gate_active_last": res_cth["btc_bear_gate_active_last"],
        }

    # 6. Porte de causalite automatisee (0,0 diff sur US & EU + VIX same-day lag EU)
    causality = run_causality_gate(panels, precomps)
    if not causality["passed"]:
        raise RuntimeError(f"ECHEC PORTE DE CAUSALITE V4.0 : {causality}")

    # 7. Verdict scientifique global honnete
    eu_full_stats = stats_export["EU"]["eu_full_2011_2026"]["strategies"]
    us_full_stats = stats_export["US"]["us_full_2008_2026"]["strategies"]
    best_eu = max(eu_full_stats, key=lambda r: r["sharpe"])
    best_us = max(us_full_stats, key=lambda r: r["sharpe"])

    global_verdict = (
        f"INCONCLUSIF / PAPER TRADING UNIQUEMENT (NO-GO argent réel) — "
        f"PBO US={cpcv_export['US']['pbo']:.2f}, EU={cpcv_export['EU']['pbo']:.2f} ; "
        f"meilleur Sharpe EU ({best_eu['strategy']}={best_eu['sharpe']:.2f}, MaxDD={best_eu['max_dd']*100:.1f} %) ; "
        f"fenêtre prospective live 2026+ en cours."
    )

    pd.DataFrame(perf_rows).to_csv(PERF_CSV_PATH, index=False)
    pd.DataFrame(stats_rows).to_csv(STATS_CSV_PATH, index=False)

    val_obj = {
        "version": "V4.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "plan_sha256": col.verify_plan_freeze(),
        "global_verdict": global_verdict,
        "hard_go_thresholds": {
            "pbo_lt": 0.20,
            "p_holm_lt": 0.05,
            "white_rc_p_lt": 0.05,
            "dsr_n30_gt": 0.95,
            "hlz_tstat_gt": 3.0,
            "survives_stress_x2_j2": True,
            "prospective_live_window_completed": False,
        },
        "windows": WINDOWS_BY_PANEL,
        "highlight_years": HIGHLIGHT_YEARS_BY_PANEL,
        "dataset_spans": {
            pid: {
                "start": panels[pid]["date_strs"][0],
                "end": panels[pid]["date_strs"][-1],
                "sessions": panels[pid]["n_days"],
                "eligible_dates": panels[pid]["eligible_dates"],
            }
            for pid in ("US", "EU")
        },
        "cpcv_pbo": cpcv_export,
        "stats": stats_export,
        "ablation_meta": ablation_export,
        "yearly_stress": yearly_stress_export,
        "allocation_history": alloc_history_export,
        "causality_gate": causality,
        "performances": perf_rows,
        "curves": curves_export,
        "open_positions": open_pos_export,
        "recent_trades": recent_trades_export,
    }

    VAL_JSON_PATH.write_text(json.dumps(val_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return val_obj


def main() -> None:
    val = run_full_validation()
    print("=== QUANTLAB V4.0 — VALIDATION CPCV/PBO & ANTI-OVERFITTING ===")
    print("Verdict :", val["global_verdict"])
    print("Causality Gate :", "PASS (0.0 diff)" if val["causality_gate"]["passed"] else "FAIL")
    for pid in ("US", "EU"):
        c = val["cpcv_pbo"][pid]
        ab = val["ablation_meta"][pid]
        print(f"  [{pid}] CPCV(S=8, 70 splits, purge=20j) : PBO={c['pbo']:.4f}, P(loss OOS)={c['prob_oos_loss']:.4f}, mean IS SR={c['mean_is_sharpe']:.2f} -> OOS SR={c['mean_oos_sharpe']:.2f}")
        print(f"  [{pid}] Ablation Meta vs Base : dCAGR={ab['delta_cagr']*100:+.2f}%, dSharpe={ab['delta_sharpe']:+.3f}, dMaxDD={ab['delta_max_dd']*100:+.2f}%")


if __name__ == "__main__":
    main()
