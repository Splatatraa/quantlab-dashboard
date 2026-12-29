"""QuantLab V2.9 - Statistiques anti-biais ultra-rigoureuses (4 fenetres, White RC, DSR N=5 & N=20).

Conformement a PLAN_V29.md :
- Bootstrap circulaire par blocs (block=20, 5 000 tirages, graine 20261229) vs CW8_BH
  sur TOUTES les 4 fenetres : 2011-2015 (crises inedites), 2016-2019, 2020-2026 (Post-V2.8 Semi-OOS),
  et 2011-2026 (16 ans multi-regimes).
- Holm-Bonferroni (N=5), White's Reality Check (2000) max-t bootstrap sur les 5 strategies actives,
  et Deflated Sharpe Ratio pour N=5 (V2.9) ET N_cumul=20 (V2.7 + V2.8 + V2.9 cumules).
- Audit rotation & risque : Calmar, Ulcer Index, reduction Max DD vs CW8_BH, frais (EUR & bps/an),
  ordres/an.
- Porte de verdict honnete stricte (NO-GO par defaut).
"""
from __future__ import annotations

import math
import numpy as np
from scipy.stats import kurtosis, norm, skew

BOOTSTRAP_REPS = 5000
BOOTSTRAP_BLOCK = 20
BOOTSTRAP_SEED = 20261229
TRADING_DAYS_YEAR = 252.0
EULER_GAMMA = 0.5772156649015329
N_V29_STRATEGIES = 5
N_CUMUL_ALL_QUANTLAB = 20  # 10 strategies V2.7 + 5 strategies V2.8 + 5 strategies V2.9


def compute_daily_returns(nav: np.ndarray, initial_capital: float) -> np.ndarray:
    nav_arr = np.asarray(nav, dtype=float)
    if len(nav_arr) == 0 or initial_capital <= 0:
        return np.array([], dtype=float)
    nav_full = np.concatenate([[float(initial_capital)], nav_arr])
    return nav_full[1:] / nav_full[:-1] - 1.0


def compute_series_metrics(
    nav: np.ndarray,
    initial_capital: float,
    fees_eur: float = 0.0,
    orders: int = 0,
) -> dict:
    nav = np.asarray(nav, dtype=float)
    if len(nav) < 1 or initial_capital <= 0:
        return {
            "final": float(initial_capital),
            "net_return": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": None,
            "max_dd": 0.0,
            "calmar": None,
            "ulcer_index": 0.0,
            "es5": 0.0,
            "fee_drag_bps_yr": 0.0,
            "trades_per_year": 0.0,
        }

    nav_full = np.concatenate([[float(initial_capital)], nav])
    ret = nav_full[1:] / nav_full[:-1] - 1.0
    n_days = len(ret)
    years = n_days / TRADING_DAYS_YEAR
    final = float(nav[-1])
    net_ret = final / initial_capital - 1.0
    cagr = (final / initial_capital) ** (1.0 / years) - 1.0 if years > 0 and final > 0 else -1.0

    std_d = float(np.std(ret, ddof=1)) if n_days > 1 else 0.0
    ann_vol = std_d * math.sqrt(TRADING_DAYS_YEAR)
    mean_d = float(np.mean(ret))
    sharpe = (mean_d / std_d) * math.sqrt(TRADING_DAYS_YEAR) if std_d > 1e-12 else None

    peaks = np.maximum.accumulate(nav_full)
    dd_series = 1.0 - nav_full[1:] / np.where(peaks[1:] > 0, peaks[1:], 1.0)
    max_dd = float(np.max(dd_series))
    calmar = (cagr / max_dd) if max_dd > 1e-9 else None
    ulcer_index = float(np.sqrt(np.mean(dd_series ** 2)))

    q5 = float(np.quantile(ret, 0.05))
    tail = ret[ret <= q5]
    es5 = float(-np.mean(tail)) if len(tail) > 0 else 0.0

    avg_nav = float(np.mean(nav)) if len(nav) > 0 else float(initial_capital)
    fee_drag_bps_yr = ((fees_eur / max(avg_nav, 1.0)) / max(years, 1e-6)) * 10000.0
    trades_per_year = orders / max(years, 1e-6)

    return {
        "final": round(final, 2),
        "net_return": round(net_ret, 6),
        "cagr": round(cagr, 6),
        "ann_vol": round(ann_vol, 6),
        "sharpe": round(sharpe, 4) if sharpe is not None else None,
        "max_dd": round(max_dd, 6),
        "calmar": round(calmar, 4) if calmar is not None else None,
        "ulcer_index": round(ulcer_index, 6),
        "es5": round(es5, 6),
        "fee_drag_bps_yr": round(fee_drag_bps_yr, 2),
        "trades_per_year": round(trades_per_year, 2),
    }


def _circular_block_indices(n: int, block_len: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    n_blocks = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=(reps, n_blocks))
    offsets = np.arange(block_len)[None, None, :]
    idx = (starts[:, :, None] + offsets) % n
    return idx.reshape(reps, -1)[:, :n]


def deflated_sharpe_ratio(ret: np.ndarray, n_trials: int) -> float:
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) sur rendements journaliers."""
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


def evaluate_panel_bootstrap_and_wrc(
    strat_returns: dict[str, np.ndarray],
    bench_ret: np.ndarray,
    stress_survives_map: dict[str, bool],
    window_id: str,
    block_len: int = BOOTSTRAP_BLOCK,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Execute le bootstrap circulaire apparie commun a toutes les strategies actives
    + White's Reality Check (max-t bootstrap) + Holm-Bonferroni + DSR (N=5 et N=20).
    """
    names = list(strat_returns.keys())
    r_b = np.asarray(bench_ret, dtype=float)
    n = len(r_b)
    for k in names:
        n = min(n, len(strat_returns[k]))
    r_b = r_b[:n]
    years = n / TRADING_DAYS_YEAR

    rng = np.random.default_rng(seed)
    idx = _circular_block_indices(n, block_len, reps, rng)

    # Precalcul benchmark (economie memoire + vitesse sur 16 ans x 5000 tirages par chunks)
    log_b = np.log1p(np.clip(r_b, -0.9999, None))
    obs_cagr_b = float(np.exp(np.sum(log_b) / years) - 1.0)
    b_std = float(np.std(r_b, ddof=1))
    obs_sr_b = float(np.mean(r_b) / b_std * math.sqrt(TRADING_DAYS_YEAR)) if b_std > 1e-12 else 0.0
    obs_nav_b = np.cumprod(1.0 + r_b)
    obs_dd_b = float(np.max(1.0 - obs_nav_b / np.maximum.accumulate(np.concatenate([[1.0], obs_nav_b]))[1:]))

    # Traitement par blocs de tirages (500 a la fois) pour maintenir une empreinte RAM minimale (< 50 Mo)
    chunk = 500
    cagr_b_bs = np.empty(reps, dtype=float)
    sr_b_bs = np.empty(reps, dtype=float)
    dd_b_bs = np.empty(reps, dtype=float)

    for start in range(0, reps, chunk):
        end = min(reps, start + chunk)
        sl = idx[start:end]
        bs_b = r_b[sl]
        cagr_b_bs[start:end] = np.exp(np.sum(log_b[sl], axis=1) / years) - 1.0
        sd = np.std(bs_b, axis=1, ddof=1)
        sr_b_bs[start:end] = np.where(sd > 1e-12, np.mean(bs_b, axis=1) / np.where(sd > 1e-12, sd, 1.0) * math.sqrt(TRADING_DAYS_YEAR), 0.0)
        nav_b = np.cumprod(1.0 + bs_b, axis=1)
        peaks_b = np.maximum.accumulate(np.concatenate([np.ones((end - start, 1)), nav_b], axis=1), axis=1)[:, 1:]
        dd_b_bs[start:end] = np.max(1.0 - nav_b / peaks_b, axis=1)

    per_strat_raw = []
    t_obs_list = []
    t_centered_mat = np.empty((len(names), reps), dtype=float)

    for k_idx, name in enumerate(names):
        r_s = np.asarray(strat_returns[name], dtype=float)[:n]
        log_s = np.log1p(np.clip(r_s, -0.9999, None))
        obs_cagr_s = float(np.exp(np.sum(log_s) / years) - 1.0)
        obs_exc = obs_cagr_s - obs_cagr_b

        s_std = float(np.std(r_s, ddof=1))
        obs_sr_s = float(np.mean(r_s) / s_std * math.sqrt(TRADING_DAYS_YEAR)) if s_std > 1e-12 else 0.0
        obs_sr_diff = obs_sr_s - obs_sr_b

        obs_nav_s = np.cumprod(1.0 + r_s)
        obs_dd_s = float(np.max(1.0 - obs_nav_s / np.maximum.accumulate(np.concatenate([[1.0], obs_nav_s]))[1:]))
        obs_dd_diff = obs_dd_s - obs_dd_b

        exc_bs = np.empty(reps, dtype=float)
        sr_diff_bs = np.empty(reps, dtype=float)
        dd_diff_bs = np.empty(reps, dtype=float)

        for start in range(0, reps, chunk):
            end = min(reps, start + chunk)
            sl = idx[start:end]
            bs_s = r_s[sl]
            cagr_s = np.exp(np.sum(log_s[sl], axis=1) / years) - 1.0
            exc_bs[start:end] = cagr_s - cagr_b_bs[start:end]
            sd = np.std(bs_s, axis=1, ddof=1)
            sr_s = np.where(sd > 1e-12, np.mean(bs_s, axis=1) / np.where(sd > 1e-12, sd, 1.0) * math.sqrt(TRADING_DAYS_YEAR), 0.0)
            sr_diff_bs[start:end] = sr_s - sr_b_bs[start:end]
            nav_s = np.cumprod(1.0 + bs_s, axis=1)
            peaks_s = np.maximum.accumulate(np.concatenate([np.ones((end - start, 1)), nav_s], axis=1), axis=1)[:, 1:]
            dd_s = np.max(1.0 - nav_s / peaks_s, axis=1)
            dd_diff_bs[start:end] = dd_s - dd_b_bs[start:end]

        p_raw = float((np.sum(exc_bs <= 0.0) + 1.0) / (reps + 1.0))
        se_exc = float(np.std(exc_bs, ddof=1))
        se_safe = max(se_exc, 1e-6)
        t_obs = obs_exc / se_safe
        t_obs_list.append(t_obs)
        t_centered_mat[k_idx, :] = (exc_bs - obs_exc) / se_safe

        per_strat_raw.append(
            {
                "strategy": name,
                "excess_ann_vs_cw8": round(obs_exc, 6),
                "ci95_low_excess": round(float(np.quantile(exc_bs, 0.025)), 6),
                "ci95_high_excess": round(float(np.quantile(exc_bs, 0.975)), 6),
                "t_stat_excess": round(t_obs, 4),
                "sharpe_diff_vs_cw8": round(obs_sr_diff, 4),
                "ci95_low_sharpe_diff": round(float(np.quantile(sr_diff_bs, 0.025)), 4),
                "ci95_high_sharpe_diff": round(float(np.quantile(sr_diff_bs, 0.975)), 4),
                "max_dd_diff_vs_cw8": round(obs_dd_diff, 6),
                "ci95_low_dd_diff": round(float(np.quantile(dd_diff_bs, 0.025)), 6),
                "ci95_high_dd_diff": round(float(np.quantile(dd_diff_bs, 0.975)), 6),
                "p_raw_vs_cw8": round(p_raw, 4),
                "dsr_n5": deflated_sharpe_ratio(r_s, N_V29_STRATEGIES),
                "dsr_n20": deflated_sharpe_ratio(r_s, N_CUMUL_ALL_QUANTLAB),
                "survives_stress": bool(stress_survives_map.get(name, False)),
            }
        )

    # White's Reality Check (max-t bootstrap sur les 5 strategies actives)
    max_t_obs = float(max(t_obs_list)) if t_obs_list else 0.0
    max_t_null = np.max(t_centered_mat, axis=0)
    white_rc_p = round(float((np.sum(max_t_null >= max_t_obs) + 1.0) / (reps + 1.0)), 4)

    p_holms = holm_bonferroni([r["p_raw_vs_cw8"] for r in per_strat_raw])
    is_semi_oos = window_id in ("2020_2026", "2011_2026")

    rows = []
    for r, ph in zip(per_strat_raw, p_holms):
        r["p_holm"] = ph
        r["white_rc_p"] = white_rc_p
        passes_all_stats = (
            ph < 0.05
            and white_rc_p < 0.05
            and r["dsr_n20"] > 0.95
            and r["ci95_low_excess"] > 0.0
            and r["survives_stress"]
        )
        if passes_all_stats:
            r["verdict"] = "SEMI-OOS PASS (PROSPECTIF REQUIS)" if is_semi_oos else "STAT_PASS (PROSPECTIF REQUIS)"
            r["validated_for_real_money"] = False  # Validation prospective live >= 2026-12-29 obligatoire
        else:
            r["verdict"] = "INCONCLUSIF"
            r["validated_for_real_money"] = False
        rows.append(r)

    return {
        "window_id": window_id,
        "n_sessions": int(n),
        "bootstrap_reps": int(reps),
        "bootstrap_block": int(block_len),
        "white_rc_max_t": round(max_t_obs, 4),
        "white_rc_p": white_rc_p,
        "dsr_trials_v29": N_V29_STRATEGIES,
        "dsr_trials_cumul": N_CUMUL_ALL_QUANTLAB,
        "is_semi_oos_window": is_semi_oos,
        "strategies": rows,
    }
