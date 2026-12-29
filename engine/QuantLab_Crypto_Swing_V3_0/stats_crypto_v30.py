"""QuantLab V3.0 - Statistiques Anti-Biais, Porte de Causalite & Evaluation Complete OOS.

Conforme strictement a PLAN_V30.md :
- Bootstrap circulaire par blocs (block=14 jours, 5 000 tirages, graine 20261229) vs BTC_BH
  sur oos_2022_2026 (5 ans vierges), full_2019_2026 (8 ans) et is_2019_2021 (3 ans).
- Holm-Bonferroni (N=5), White's Reality Check (max-t bootstrap sur les 5 strategies actives),
  et Deflated Sharpe Ratio pour N=5 (V3.0) et N_cumul=25 (cumul QuantLab V2.7 -> V3.0).
- Porte automatisee anti-look-ahead (perturbation de tous les prix > 2024-06-30 => diff exact 0,0
  sur tous les signaux, probabilites ML, trades et NAVs <= 2024-06-30).
- Verdict strict et honnete (jamais de GO argent reel sans validation simultanee de toutes les portes).
"""
from __future__ import annotations

import copy
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, norm, skew

import collecte_crypto_v30 as col
import crypto_engine_v30 as eng

ROOT = Path(__file__).resolve().parent
PERF_CSV_PATH = ROOT / "performances_crypto_v30.csv"
STATS_CSV_PATH = ROOT / "stats_crypto_v30.csv"
VAL_JSON_PATH = ROOT / "validation_crypto_v30.json"

BOOTSTRAP_REPS = 5000
BOOTSTRAP_BLOCK = 14
BOOTSTRAP_SEED = 20261229
TRADING_DAYS_CRYPTO = 365.0
EULER_GAMMA = 0.5772156649015329
N_V30_STRATEGIES = 5
N_CUMUL_ALL_QUANTLAB = 25  # 10 (V2.7) + 5 (V2.8) + 5 (V2.9) + 5 (V3.0)
CAUSALITY_CUT_DATE = "2024-06-30"
CAPITALS_EUR = [100.0, 1000.0]
UTC = timezone.utc


def compute_daily_returns(nav: np.ndarray, initial_capital: float) -> np.ndarray:
    nav_arr = np.asarray(nav, dtype=float)
    if len(nav_arr) == 0 or initial_capital <= 0.0:
        return np.array([], dtype=float)
    nav_full = np.concatenate([[float(initial_capital)], nav_arr])
    return nav_full[1:] / nav_full[:-1] - 1.0


def compute_series_metrics(
    nav: np.ndarray,
    initial_capital: float,
    fees_eur: float = 0.0,
    orders: int = 0,
) -> dict:
    nav_arr = np.asarray(nav, dtype=float)
    if len(nav_arr) < 1 or initial_capital <= 0.0:
        return {
            "final": float(initial_capital),
            "net_return": 0.0,
            "cagr": 0.0,
            "ann_vol": 0.0,
            "sharpe": None,
            "max_dd": 0.0,
            "calmar": None,
            "ulcer_index": 0.0,
            "fee_drag_bps_yr": 0.0,
            "trades_per_year": 0.0,
        }

    nav_full = np.concatenate([[float(initial_capital)], nav_arr])
    ret = nav_full[1:] / nav_full[:-1] - 1.0
    n_days = len(ret)
    years = n_days / TRADING_DAYS_CRYPTO
    final = float(nav_arr[-1])
    net_ret = final / initial_capital - 1.0
    cagr = (final / initial_capital) ** (1.0 / years) - 1.0 if (years > 0.0 and final > 0.0) else -1.0

    std_d = float(np.std(ret, ddof=1)) if n_days > 1 else 0.0
    ann_vol = std_d * math.sqrt(TRADING_DAYS_CRYPTO)
    mean_d = float(np.mean(ret))
    sharpe = (mean_d / std_d) * math.sqrt(TRADING_DAYS_CRYPTO) if std_d > 1e-12 else None

    peaks = np.maximum.accumulate(nav_full)
    dd_series = 1.0 - nav_full[1:] / np.where(peaks[1:] > 0.0, peaks[1:], 1.0)
    max_dd = float(np.max(dd_series))
    calmar = (cagr / max_dd) if max_dd > 1e-9 else None
    ulcer_index = float(np.sqrt(np.mean(dd_series ** 2)))

    avg_nav = float(np.mean(nav_arr)) if len(nav_arr) > 0 else float(initial_capital)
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
    """Deflated Sharpe Ratio (Bailey & Lopez de Prado 2014) sur rendements journaliers crypto."""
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
    trade_stats_map: dict[str, dict],
    calmar_map: dict[str, float | None],
    window_id: str,
    block_len: int = BOOTSTRAP_BLOCK,
    reps: int = BOOTSTRAP_REPS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Bootstrap circulaire par blocs (block=14, 5000 reps) + White's Reality Check + Holm + DSR (N=5 & N=25)."""
    names = list(strat_returns.keys())
    r_b = np.asarray(bench_ret, dtype=float)
    n = len(r_b)
    for k in names:
        n = min(n, len(strat_returns[k]))
    r_b = r_b[:n]
    years = n / TRADING_DAYS_CRYPTO

    rng = np.random.default_rng(seed)
    idx = _circular_block_indices(n, block_len, reps, rng)

    log_b = np.log1p(np.clip(r_b, -0.9999, None))
    obs_cagr_b = float(np.exp(np.sum(log_b) / years) - 1.0)
    b_std = float(np.std(r_b, ddof=1))
    obs_sr_b = float(np.mean(r_b) / b_std * math.sqrt(TRADING_DAYS_CRYPTO)) if b_std > 1e-12 else 0.0
    obs_nav_b = np.cumprod(1.0 + r_b)
    obs_dd_b = float(np.max(1.0 - obs_nav_b / np.maximum.accumulate(np.concatenate([[1.0], obs_nav_b]))[1:]))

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
        sr_b_bs[start:end] = np.where(
            sd > 1e-12,
            np.mean(bs_b, axis=1) / np.where(sd > 1e-12, sd, 1.0) * math.sqrt(TRADING_DAYS_CRYPTO),
            0.0,
        )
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
        obs_sr_s = float(np.mean(r_s) / s_std * math.sqrt(TRADING_DAYS_CRYPTO)) if s_std > 1e-12 else 0.0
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
            sr_s = np.where(
                sd > 1e-12,
                np.mean(bs_s, axis=1) / np.where(sd > 1e-12, sd, 1.0) * math.sqrt(TRADING_DAYS_CRYPTO),
                0.0,
            )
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

        ts = trade_stats_map.get(name, {})
        per_strat_raw.append(
            {
                "window_id": window_id,
                "strategy": name,
                "excess_cagr_vs_btc": round(obs_exc, 6),
                "ci95_low_excess": round(float(np.quantile(exc_bs, 0.025)), 6),
                "ci95_high_excess": round(float(np.quantile(exc_bs, 0.975)), 6),
                "t_stat_excess": round(t_obs, 4),
                "sharpe_diff_vs_btc": round(obs_sr_diff, 4),
                "ci95_low_sharpe_diff": round(float(np.quantile(sr_diff_bs, 0.025)), 4),
                "ci95_high_sharpe_diff": round(float(np.quantile(sr_diff_bs, 0.975)), 4),
                "max_dd_diff_vs_btc": round(obs_dd_diff, 6),
                "ci95_low_dd_diff": round(float(np.quantile(dd_diff_bs, 0.025)), 6),
                "ci95_high_dd_diff": round(float(np.quantile(dd_diff_bs, 0.975)), 6),
                "calmar": calmar_map.get(name),
                "closed_trades": ts.get("closed_trades", 0),
                "win_rate": ts.get("win_rate", 0.0),
                "profit_factor": ts.get("profit_factor"),
                "expectancy_eur": ts.get("expectancy_eur", 0.0),
                "avg_hold_days": ts.get("avg_hold_days", 0.0),
                "p_raw_vs_btc": round(p_raw, 4),
                "dsr_n5": deflated_sharpe_ratio(r_s, N_V30_STRATEGIES),
                "dsr_n25": deflated_sharpe_ratio(r_s, N_CUMUL_ALL_QUANTLAB),
                "survives_stress": bool(stress_survives_map.get(name, False)),
            }
        )

    # White's Reality Check (max-t bootstrap sur les 5 strategies actives)
    max_t_obs = float(max(t_obs_list)) if t_obs_list else 0.0
    max_t_null = np.max(t_centered_mat, axis=0)
    white_rc_p = round(float((np.sum(max_t_null >= max_t_obs) + 1.0) / (reps + 1.0)), 4)

    p_holm_list = holm_bonferroni([r["p_raw_vs_btc"] for r in per_strat_raw])

    final_rows = []
    any_alpha_pass = False
    for row, p_h in zip(per_strat_raw, p_holm_list):
        row["p_holm"] = p_h
        row["white_rc_p"] = white_rc_p
        passes_all = (
            p_h < 0.05
            and white_rc_p < 0.05
            and row["dsr_n25"] > 0.95
            and row["ci95_low_excess"] > 0.0
            and row["survives_stress"]
        )
        improves_risk = (row["max_dd_diff_vs_btc"] < -0.05) and (row["sharpe_diff_vs_btc"] > 0.0)
        if passes_all:
            any_alpha_pass = True
            row["verdict"] = "ALPHA_STATISTIQUE_VALIDE"
        elif improves_risk:
            row["verdict"] = "RISQUE_AMELIORE_NO_GO_ALPHA"
        else:
            row["verdict"] = "INCONCLUSIF_NO_GO"
        row["passes_all_alpha_gates"] = bool(passes_all)
        row["improves_risk_vs_btc"] = bool(improves_risk)
        final_rows.append(row)

    return {
        "window_id": window_id,
        "n_days": int(n),
        "bootstrap_reps": reps,
        "bootstrap_block_days": block_len,
        "bootstrap_seed": seed,
        "bench_cagr": round(obs_cagr_b, 6),
        "bench_sharpe": round(obs_sr_b, 4),
        "bench_max_dd": round(obs_dd_b, 6),
        "white_rc_max_t": round(max_t_obs, 4),
        "white_rc_p": white_rc_p,
        "any_alpha_pass": any_alpha_pass,
        "strategies": final_rows,
    }


def run_causality_gate(dataset: dict, base_precomp: dict, cut_date: str = CAUSALITY_CUT_DATE) -> dict:
    """Porte anti-look-ahead automatisee : perturbe tous les prix strictement > cut_date.

    DOIT produire une difference exacte de 0,0 sur tous les signaux, probabilites ML,
    trades et NAVs <= cut_date pour les 5 strategies actives.
    """
    dates = dataset["dates"]
    cut_ts = pd.Timestamp(cut_date)
    future_mask = dates > cut_ts
    upto_mask = dates <= cut_ts

    pert = copy.deepcopy(dataset)
    rng = np.random.default_rng(42)
    n_fut = int(np.sum(future_mask))
    for col_name in ("open", "high", "low", "close"):
        df = pert[col_name].copy()
        for sym in pert["symbols"]:
            mult = rng.uniform(0.45, 1.85, size=n_fut)
            df.loc[future_mask, sym] = df.loc[future_mask, sym].to_numpy(dtype=float) * mult
        pert[col_name] = df
    # Conserver enveloppe OHLC valide apres perturbation
    o_f = pert["open"].loc[future_mask]
    c_f = pert["close"].loc[future_mask]
    pert["low"].loc[future_mask] = np.minimum(pert["low"].loc[future_mask], np.minimum(o_f, c_f))
    pert["high"].loc[future_mask] = np.maximum(pert["high"].loc[future_mask], np.maximum(o_f, c_f))

    pert_precomp = eng.precompute_indicators(pert, include_ml=True)

    # 1. Diff exact sur probabilites ML <= cut_date
    p_base = base_precomp["ml"]["probs"][upto_mask]
    p_pert = pert_precomp["ml"]["probs"][upto_mask]
    finite_both = np.isfinite(p_base) & np.isfinite(p_pert)
    nan_mismatch = int(np.sum(np.isnan(p_base) != np.isnan(p_pert)))
    max_ml_diff = float(np.max(np.abs(p_base[finite_both] - p_pert[finite_both]))) if np.any(finite_both) else 0.0

    # 2. Diff exact sur NAVs et trades <= cut_date pour les 5 strategies actives sur OOS 2022-2026
    oos_start = eng.WINDOWS["oos_2022_2026"]["start"]
    oos_end = dates[-1].date().isoformat()
    max_nav_diff = 0.0
    trade_diffs = 0
    per_strat = {}

    for strat in eng.ACTIVE_STRATEGIES:
        r_base = eng.run_strategy_backtest(dataset, base_precomp, strat, oos_start, oos_end, 100.0, "spot_pro")
        r_pert = eng.run_strategy_backtest(pert, pert_precomp, strat, oos_start, oos_end, 100.0, "spot_pro")

        d_arr = pd.to_datetime(r_base["dates"])
        m_u = np.asarray(d_arr <= cut_ts, dtype=bool)
        diff_nav = float(np.max(np.abs(r_base["nav"][m_u] - r_pert["nav"][m_u])))
        max_nav_diff = max(max_nav_diff, diff_nav)

        tr_b = [t for t in r_base["trades"] if t["exit_date"] <= cut_date]
        tr_p = [t for t in r_pert["trades"] if t["exit_date"] <= cut_date]
        t_mismatch = 0 if tr_b == tr_p else 1
        trade_diffs += t_mismatch
        per_strat[strat] = {
            "max_nav_diff_eur": diff_nav,
            "trades_identical_upto_cut": (t_mismatch == 0),
            "n_trades_upto_cut": len(tr_b),
        }

    passed = (nan_mismatch == 0) and (max_ml_diff == 0.0) and (max_nav_diff == 0.0) and (trade_diffs == 0)
    return {
        "cut_date": cut_date,
        "passed": bool(passed),
        "nan_mismatch_ml": nan_mismatch,
        "max_ml_prob_diff_upto_cut": max_ml_diff,
        "max_nav_diff_upto_cut_eur": max_nav_diff,
        "strategies_with_trade_diff": trade_diffs,
        "per_strategy": per_strat,
    }


def _downsample_curve(dates: list[str], nav: np.ndarray, max_points: int = 260) -> tuple[list[str], list[float]]:
    n = len(dates)
    if n <= max_points:
        return list(dates), [round(float(x), 2) for x in nav]
    step = max(1, n // max_points)
    idxs = list(range(0, n, step))
    if idxs[-1] != n - 1:
        idxs.append(n - 1)
    return [dates[i] for i in idxs], [round(float(nav[i]), 2) for i in idxs]


def run_full_validation() -> dict:
    col.verify_plan_freeze()
    dataset = col.load_aligned_crypto_dataset()
    precomp = eng.precompute_indicators(dataset, include_ml=True)

    last_date_iso = dataset["dates"][-1].date().isoformat()
    windows_eff = {
        "is_2019_2021": {**eng.WINDOWS["is_2019_2021"]},
        "oos_2022_2026": {**eng.WINDOWS["oos_2022_2026"], "end": last_date_iso},
        "full_2019_2026": {**eng.WINDOWS["full_2019_2026"], "end": last_date_iso},
    }

    perf_rows: list[dict] = []
    curves_nested: dict = {}
    recent_trades_nested: dict = {}
    open_pos_nested: dict = {}

    # Stockage des rendements quotidiens 100 EUR (spot_pro & stress) pour bootstrap
    daily_rets_by_win: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    trade_stats_by_win: dict[str, dict[str, dict]] = {}
    calmar_by_win: dict[str, dict[str, float | None]] = {}
    stress_cagr_by_win: dict[str, dict[str, float]] = {}

    for win_id, wmeta in windows_eff.items():
        curves_nested[win_id] = {}
        recent_trades_nested[win_id] = {}
        open_pos_nested[win_id] = {}
        daily_rets_by_win[win_id] = {"spot_pro": {}, "stress": {}}
        trade_stats_by_win[win_id] = {}
        calmar_by_win[win_id] = {}
        stress_cagr_by_win[win_id] = {}

        for cap in CAPITALS_EUR:
            cap_key = str(int(cap))
            curves_nested[win_id][cap_key] = {}
            recent_trades_nested[win_id][cap_key] = {}
            open_pos_nested[win_id][cap_key] = {}

            for fee_id in eng.FEE_PROFILES:
                btc_res = eng.run_strategy_backtest(
                    dataset, precomp, "BTC_BH", wmeta["start"], wmeta["end"], cap, fee_id
                )
                btc_m = compute_series_metrics(btc_res["nav"], cap, btc_res["total_fees_eur"], btc_res["orders"])
                btc_cagr = btc_m["cagr"]

                curve_dates_ds: list[str] = []
                series_map: dict[str, list[float]] = {}
                trades_map: dict[str, list[dict]] = {}
                open_map: dict[str, list[dict]] = {}

                for strat in eng.ALL_STRATEGIES:
                    res = (
                        btc_res
                        if strat == "BTC_BH"
                        else eng.run_strategy_backtest(
                            dataset, precomp, strat, wmeta["start"], wmeta["end"], cap, fee_id
                        )
                    )
                    m = compute_series_metrics(res["nav"], cap, res["total_fees_eur"], res["orders"])
                    ts = res["trade_stats"]

                    row = {
                        "window_id": win_id,
                        "capital": int(cap),
                        "fee_profile": fee_id,
                        "strategy": strat,
                        "is_benchmark": strat in eng.BENCHMARKS,
                        "final": m["final"],
                        "net_return": m["net_return"],
                        "cagr": m["cagr"],
                        "ann_vol": m["ann_vol"],
                        "sharpe": m["sharpe"],
                        "max_dd": m["max_dd"],
                        "calmar": m["calmar"],
                        "ulcer_index": m["ulcer_index"],
                        "orders": res["orders"],
                        "closed_trades": ts["closed_trades"],
                        "win_rate": ts["win_rate"],
                        "profit_factor": ts["profit_factor"],
                        "expectancy_eur": ts["expectancy_eur"],
                        "avg_hold_days": ts["avg_hold_days"],
                        "fees_eur": round(res["total_fees_eur"], 2),
                        "fee_drag_bps_yr": m["fee_drag_bps_yr"],
                        "avg_exposure": res["avg_exposure"],
                        "excess_cagr_vs_btc": round(m["cagr"] - btc_cagr, 6),
                    }
                    perf_rows.append(row)

                    d_ds, v_ds = _downsample_curve(res["dates"], res["nav"], max_points=260)
                    curve_dates_ds = d_ds
                    series_map[strat] = v_ds

                    if strat in eng.ACTIVE_STRATEGIES:
                        trades_map[strat] = res["trades"][-20:]
                        open_map[strat] = res["open_positions"]

                    if int(cap) == 100 and fee_id == "spot_pro":
                        daily_rets_by_win[win_id]["spot_pro"][strat] = compute_daily_returns(res["nav"], cap)
                        trade_stats_by_win[win_id][strat] = ts
                        calmar_by_win[win_id][strat] = m["calmar"]
                    if int(cap) == 100 and fee_id == "stress":
                        daily_rets_by_win[win_id]["stress"][strat] = compute_daily_returns(res["nav"], cap)
                        stress_cagr_by_win[win_id][strat] = m["cagr"]

                curves_nested[win_id][cap_key][fee_id] = {
                    "dates": curve_dates_ds,
                    "series": series_map,
                }
                recent_trades_nested[win_id][cap_key][fee_id] = trades_map
                open_pos_nested[win_id][cap_key][fee_id] = open_map

    # Bootstrap circulaire, White's Reality Check, Holm-Bonferroni & DSR (N=5 et N=25)
    stats_by_window: dict = {}
    stats_csv_rows: list[dict] = []

    for win_id in ("oos_2022_2026", "full_2019_2026", "is_2019_2021"):
        btc_ret = daily_rets_by_win[win_id]["spot_pro"]["BTC_BH"]
        btc_stress_cagr = stress_cagr_by_win[win_id]["BTC_BH"]
        strat_rets = {s: daily_rets_by_win[win_id]["spot_pro"][s] for s in eng.ACTIVE_STRATEGIES}
        stress_survives = {
            s: (stress_cagr_by_win[win_id][s] > 0.0 and stress_cagr_by_win[win_id][s] >= btc_stress_cagr)
            for s in eng.ACTIVE_STRATEGIES
        }
        res_st = evaluate_panel_bootstrap_and_wrc(
            strat_returns=strat_rets,
            bench_ret=btc_ret,
            stress_survives_map=stress_survives,
            trade_stats_map=trade_stats_by_win[win_id],
            calmar_map=calmar_by_win[win_id],
            window_id=win_id,
        )
        stats_by_window[win_id] = res_st
        stats_csv_rows.extend(res_st["strategies"])

    # Porte de causalite anti-look-ahead (cut 2024-06-30)
    causality_gate = run_causality_gate(dataset, precomp, cut_date=CAUSALITY_CUT_DATE)
    if not causality_gate["passed"]:
        raise RuntimeError(f"ECHEC PORTE CAUSALITE ANTI-LOOK-AHEAD : {causality_gate}")

    # Verdict honnete global sur le Holdout OOS vierge 2022-2026
    oos_stats = stats_by_window["oos_2022_2026"]
    risk_improvers = [r["strategy"] for r in oos_stats["strategies"] if r["improves_risk_vs_btc"]]
    alpha_winners = [r["strategy"] for r in oos_stats["strategies"] if r["passes_all_alpha_gates"]]

    if alpha_winners:
        global_verdict = (
            f"ALPHA STATISTIQUE VALIDE SUR HOLDOUT VIERGE 2022–2026 ({', '.join(alpha_winners)}) — "
            "PAPER TRADING PROSPECTIF OBLIGATOIRE AVANT TOUT CAPITAL REEL"
        )
    elif risk_improvers:
        global_verdict = (
            f"INCONCLUSIF SUR L'ALPHA — NO-GO ARGENT REEL (White RC p = {oos_stats['white_rc_p']:.3f}) · "
            f"Reduction du drawdown / ratio risque-rendement observee sur {', '.join(risk_improvers)} vs BTC_BH"
        )
    else:
        global_verdict = (
            f"INCONCLUSIF — NO-GO ARGENT REEL (White RC p = {oos_stats['white_rc_p']:.3f}, "
            "aucune strategie ne passe l'ensemble des portes statistiques OOS 2022–2026)"
        )

    pd.DataFrame(perf_rows).to_csv(PERF_CSV_PATH, index=False, lineterminator="\n")
    pd.DataFrame(stats_csv_rows).to_csv(STATS_CSV_PATH, index=False, lineterminator="\n")

    validation_obj = {
        "version": "V3.0",
        "generated_utc": datetime.now(UTC).isoformat(),
        "dataset_span": {
            "start": dataset["dates"][0].date().isoformat(),
            "end": last_date_iso,
            "days": int(len(dataset["dates"])),
        },
        "eligible_dates": dataset["eligible_dates"],
        "windows": windows_eff,
        "fee_profiles": eng.FEE_PROFILES,
        "global_verdict": global_verdict,
        "oos_alpha_winners": alpha_winners,
        "oos_risk_improvers": risk_improvers,
        "causality_gate": causality_gate,
        "ml_summary": precomp["ml"]["latest_summary"],
        "performances": perf_rows,
        "stats_by_window": stats_by_window,
        "curves": curves_nested,
        "recent_trades": recent_trades_nested,
        "open_positions": open_pos_nested,
    }
    VAL_JSON_PATH.write_text(json.dumps(validation_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return validation_obj


def main() -> None:
    res = run_full_validation()
    print(f"Validation V3.0 terminee : {res['global_verdict']}")
    cg = res["causality_gate"]
    print(
        f"Porte causalite (cut={cg['cut_date']}) : passed={cg['passed']} | "
        f"ml_diff={cg['max_ml_prob_diff_upto_cut']} | nav_diff={cg['max_nav_diff_upto_cut_eur']} | "
        f"trade_diffs={cg['strategies_with_trade_diff']}"
    )
    print("\n--- HOLDOUT OOS VIERGE 2022-2026 (100 EUR, Spot Pro 0.15%) ---")
    for r in res["performances"]:
        if r["window_id"] == "oos_2022_2026" and r["capital"] == 100 and r["fee_profile"] == "spot_pro":
            print(
                f"  {r['strategy']:<22} final={r['final']:>7.2f} EUR | CAGR={r['cagr']*100:>+6.2f}% | "
                f"SR={str(r['sharpe']):>6} | DD={r['max_dd']*100:>5.1f}% | Calmar={str(r['calmar']):>6} | "
                f"Trades={r['closed_trades']:>3} | WR={r['win_rate']*100:>5.1f}% | PF={str(r['profit_factor']):>5} | "
                f"Fees={r['fees_eur']:>5.2f} EUR"
            )
    print("\n--- STATS ANTI-BIAIS OOS 2022-2026 (vs BTC_BH, block=14, 5000 reps) ---")
    oos_st = res["stats_by_window"]["oos_2022_2026"]
    print(f"  White RC max_t={oos_st['white_rc_max_t']} | White RC p={oos_st['white_rc_p']}")
    for s in oos_st["strategies"]:
        print(
            f"  {s['strategy']:<22} exc={s['excess_cagr_vs_btc']*100:>+6.2f}% "
            f"[{s['ci95_low_excess']*100:>+6.2f}%, {s['ci95_high_excess']*100:>+6.2f}%] | "
            f"dSR={s['sharpe_diff_vs_btc']:>+5.2f} | dDD={s['max_dd_diff_vs_btc']*100:>+6.1f}% | "
            f"p_raw={s['p_raw_vs_btc']:.3f} p_holm={s['p_holm']:.3f} | "
            f"DSR5={s['dsr_n5']:.3f} DSR25={s['dsr_n25']:.3f} | stress={s['survives_stress']} | {s['verdict']}"
        )


if __name__ == "__main__":
    main()
