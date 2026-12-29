"""QuantLab V2.9 - Moteur PEA BoursoBank Low-Turnover 16 ans (2010-2026).

Simule exactement les contraintes reelles PEA BoursoBank (Euronext Paris, EUR) :
- Parts entieres (math.floor), ordre minimum 100 EUR, 0 EUR FX, 0 % impot interne PEA,
  reglement-livraison Euronext T+2, execution causale close[t-1] -> open[t] (ou J+2 en stress).
- DEUX modes de tresorerie defensive testes systematiquement :
    1) `cash_0pct` : especes non investies a 0 %
    2) `cash_estr` : poche defensive investie sur XEON.DE (proxy historique CSH2.PA, -0,10 %/an TER)
       avec les MEMES frais BoursoBank, parts entieres, minimum 100 EUR et reglement T+2 !
- 5 strategies actives low-turnover pre-enregistrees dans PLAN_V29.md :
    1. CW8_TREND_200     (SMA200 fin de mois, hysteresis 0.97 / 1.01)
    2. CW8_VOL_OVERLAY   (Moreira-Muir cible 18 % vol, plancher 25 %, bande morte 15 %)
    3. CORE_SATELLITE_PEA (70 % CW8 bande morte 15 % + 30 % Top-1 DM regional hysteresis rang <= 2)
    4. RP_VOL_Q          (Parite de risque inverse-vol 60j trimestrielle, bande morte 10 %)
    5. ML_REGIME_WF      (Logistique L2=25 purgee 21j -> w=clip(1-1.2*max(0,p-0.25),0.25,1), bande morte 20 %)
- 4 temoins : CW8_BH, EW_PEA_16Y, CASH_EUR, ESTR_BH.
- 4 fenetres : 2011-2015 (Crises inedites), 2016-2019, 2020-2026 (Post-V2.8 Semi-OOS), 2011-2026 (16 ans).
"""
from __future__ import annotations

import json
import math
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import collecte_v29 as col
import ml_regime_v29 as mlr
import stats_v29 as st29

WINDOWS = {
    "2011_2015": {
        "label": "2011–2015 (Crises inédites — 5 ans)",
        "start": "2011-01-03",
        "end": "2015-12-31",
        "tag": "UNSEEN_CRISIS",
    },
    "2016_2019": {
        "label": "2016–2019 (Milieu d'échantillon — 4 ans)",
        "start": "2016-01-04",
        "end": "2019-12-31",
        "tag": "MID_SAMPLE",
    },
    "2020_2026": {
        "label": "2020–2026 (Post-V2.8 Semi-OOS — 7 ans)",
        "start": "2020-01-02",
        "end": "2026-12-28",
        "tag": "POST_V28_SEMI_OOS",
    },
    "2011_2026": {
        "label": "2011–2026 (Multi-régimes 16 ans)",
        "start": "2011-01-03",
        "end": "2026-12-28",
        "tag": "FULL_16Y",
    },
}

FEE_PROFILES = {
    "bourso_markets": {
        "label": "BoursoMarkets (0 % achat, 0,50 % vente + 0,05 % spread)",
        "buy_comm": 0.0000,
        "buy_spread": 0.0005,
        "sell_comm": 0.0050,
        "sell_spread": 0.0005,
        "delay": 1,
    },
    "pea_standard": {
        "label": "PEA Standard (0,50 % achat & vente + 0,05 % spread)",
        "buy_comm": 0.0050,
        "buy_spread": 0.0005,
        "sell_comm": 0.0050,
        "sell_spread": 0.0005,
        "delay": 1,
    },
    "stress": {
        "label": "Stress ×2 + J+2 (1,00 % + 0,10 % spread, retard J+2)",
        "buy_comm": 0.0100,
        "buy_spread": 0.0010,
        "sell_comm": 0.0100,
        "sell_spread": 0.0010,
        "delay": 2,
    },
}

CASH_MODES = ["cash_0pct", "cash_estr"]
CAPITALS = [1000.0, 10000.0]

ACTIVE_STRATEGIES = [
    "CW8_TREND_200",
    "CW8_VOL_OVERLAY",
    "CORE_SATELLITE_PEA",
    "RP_VOL_Q",
    "ML_REGIME_WF",
]
BENCH_STRATEGIES = ["CW8_BH", "EW_PEA_16Y", "CASH_EUR", "ESTR_BH"]
ALL_STRATEGIES = BENCH_STRATEGIES + ACTIVE_STRATEGIES

MIN_ORDER_EUR = 100.0
SETTLEMENT_DAYS = 2
BUY_GAP_CUSHION = 0.97

# Parametres economiques figes dans PLAN_V29.md
TREND_EXIT_MULT = 0.97
TREND_ENTER_MULT = 1.01
VOL_OVERLAY_TARGET = 0.18
VOL_OVERLAY_FLOOR = 0.25
VOL_OVERLAY_DEADBAND = 0.15
CORE_TARGET_WEIGHT = 0.70
SAT_TARGET_WEIGHT = 0.30
CORE_DEADBAND = 0.15
RP_Q_DEADBAND = 0.10
ML_DEADBAND = 0.20


def easter_sunday(year: int) -> date:
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def euronext_holidays(year: int) -> set[date]:
    easter = easter_sunday(year)
    return {
        date(year, 1, 1),
        easter - timedelta(days=2),
        easter + timedelta(days=1),
        date(year, 5, 1),
        date(year, 12, 25),
        date(year, 12, 26),
    }


def is_euronext_trading_day(day: date) -> bool:
    if day.weekday() >= 5:
        return False
    return day not in euronext_holidays(day.year)


def add_euronext_trading_days(day: date, n: int) -> date:
    cur = day
    added = 0
    while added < n:
        cur += timedelta(days=1)
        if is_euronext_trading_day(cur):
            added += 1
    return cur


def is_euronext_month_end(day: date) -> bool:
    if not is_euronext_trading_day(day):
        return False
    nxt = add_euronext_trading_days(day, 1)
    return (nxt.year, nxt.month) != (day.year, day.month)


def next_euronext_month_end(day: date) -> date:
    cur = day
    while not is_euronext_month_end(cur):
        cur = add_euronext_trading_days(cur, 1)
    return cur


def get_month_end_indices(dates: pd.DatetimeIndex) -> list[int]:
    if len(dates) == 0:
        return []
    ym = dates.year * 100 + dates.month
    indices = [i for i in range(len(dates) - 1) if ym[i] != ym[i + 1]]
    last_d = dates[-1].date()
    nxt = add_euronext_trading_days(last_d, 1)
    if (nxt.year, nxt.month) != (last_d.year, last_d.month):
        indices.append(len(dates) - 1)
    return indices


def get_quarter_end_indices(dates: pd.DatetimeIndex) -> set[int]:
    me = get_month_end_indices(dates)
    return {i for i in me if dates[i].month in (3, 6, 9, 12)}


def get_year_end_indices(dates: pd.DatetimeIndex) -> set[int]:
    if len(dates) == 0:
        return set()
    yrs = dates.year
    out = {i for i in range(len(dates) - 1) if yrs[i] != yrs[i + 1]}
    last_d = dates[-1].date()
    if add_euronext_trading_days(last_d, 1).year != last_d.year:
        out.add(len(dates) - 1)
    return out


def precompute_signals_v29(
    dataset: dict,
    l2_penalty: float = mlr.L2_PENALTY,
    decision_indices_override: list[int] | None = None,
) -> dict:
    """Precalcule de maniere strictement causale tous les indicateurs et predictions ML."""
    dates = dataset["dates"]
    adj_df = dataset["adj_close"]
    macro_df = dataset["macro"]
    eligible_df = dataset["eligible"]

    cw8_adj = adj_df[col.PEA_BENCH]
    feats = mlr.compute_regime_features_and_target(cw8_adj, macro_df)

    # Volatilite 60j causale par ETF PEA
    ret_all = adj_df[col.PEA_ALL_ETFS].pct_change()
    vol60_df = ret_all.rolling(60, min_periods=60).std(ddof=1) * math.sqrt(252.0)

    # Momentum absolu 6M/12M (126j / 252j) par ETF satellite
    mom6_df = adj_df[col.PEA_SATELLITE_POOL].pct_change(126)
    mom12_df = adj_df[col.PEA_SATELLITE_POOL].pct_change(252)
    sat_mom_df = 0.5 * (mom6_df + mom12_df)

    me_all = get_month_end_indices(dates)
    qe_all = get_quarter_end_indices(dates)
    ye_all = get_year_end_indices(dates)

    # Indices de decision ML : toutes les fins de mois >= 2010-12 + indices supplementaires eventuels
    ml_dec_set = {i for i in me_all if i >= 220}
    if decision_indices_override:
        ml_dec_set.update(decision_indices_override)
    ml_dec_indices = sorted(ml_dec_set)

    ml_probs, ml_logs, last_model = mlr.walkforward_regime_predictions(
        cw8_adj, macro_df, ml_dec_indices, l2_penalty=l2_penalty
    )

    return {
        "dates": dates,
        "feats": feats,
        "vol60_df": vol60_df,
        "sat_mom_df": sat_mom_df,
        "eligible_df": eligible_df,
        "month_ends": set(me_all),
        "quarter_ends": qe_all,
        "year_ends": ye_all,
        "ml_probs": ml_probs,
        "ml_logs": ml_logs,
        "last_ml_model": last_model,
    }


def _select_satellite_hysteresis(
    sat_mom_row: pd.Series,
    elig_row: pd.Series,
    prev_sat: str | None,
    allowed_pool: list[str],
) -> str | None:
    """Selectionne Top-1 satellite a momentum 6M/12M > 0 avec hysteresis rang <= 2."""
    valid = []
    for sym in allowed_pool:
        if bool(elig_row.get(sym, False)):
            sc = float(sat_mom_row.get(sym, np.nan))
            if np.isfinite(sc) and sc > 0.0:
                valid.append((sym, sc))
    if not valid:
        return None
    ranked = [sym for sym, _ in sorted(valid, key=lambda kv: (-kv[1], kv[0]))]
    if prev_sat is not None and prev_sat in ranked[:2]:
        return prev_sat
    return ranked[0]


def simulate_strategy_v29(
    dataset: dict,
    signals: dict,
    strategy: str,
    start_date: str,
    end_date: str,
    initial_capital: float = 10000.0,
    fee_profile_name: str = "bourso_markets",
    cash_mode: str = "cash_0pct",
    core_only_5etf: bool = False,
    vol_target_override: float | None = None,
    deadband_override: float | None = None,
) -> dict:
    """Simule une strategie PEA BoursoBank sur [start_date, end_date] avec execution reelle.

    Supporte `cash_mode='cash_0pct'` (cash 0 %) et `cash_mode='cash_estr'` (poche defensive
    placee sur XEON.DE net de 0,10 % TER avec frais BoursoBank, parts entieres, min 100 EUR, T+2).
    """
    if cash_mode not in CASH_MODES:
        raise ValueError(f"cash_mode inconnu : {cash_mode}")
    profile = FEE_PROFILES[fee_profile_name]
    buy_rate = profile["buy_comm"] + profile["buy_spread"]
    sell_rate = profile["sell_comm"] + profile["sell_spread"]
    delay = int(profile["delay"])

    dates = dataset["dates"]
    opens = dataset["open"]
    closes = dataset["close"]
    adj_closes = dataset["adj_close"]
    dividends = dataset["dividends"]
    eligible_df = signals["eligible_df"]
    feats = signals["feats"]
    vol60_df = signals["vol60_df"]
    sat_mom_df = signals["sat_mom_df"]
    month_ends = signals["month_ends"]
    quarter_ends = signals["quarter_ends"]
    year_ends = signals["year_ends"]
    ml_probs = signals["ml_probs"]

    mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    eval_indices = np.where(mask)[0]
    if len(eval_indices) < 2:
        raise ValueError(f"Fenetre trop courte : {start_date} -> {end_date}")
    first_eval = int(eval_indices[0])
    last_eval = int(eval_indices[-1])
    init_dec = max(200, first_eval - 1)

    eq_universe = list(col.PEA_CORE_16Y) if core_only_5etf else list(col.PEA_ALL_ETFS)
    sat_pool = [s for s in col.PEA_SATELLITE_POOL if (not core_only_5etf or s in col.PEA_CORE_16Y)]

    vol_tgt = VOL_OVERLAY_TARGET if vol_target_override is None else float(vol_target_override)
    vol_db = VOL_OVERLAY_DEADBAND if deadband_override is None else float(deadband_override)
    ml_db = ML_DEADBAND if deadband_override is None else float(deadband_override)

    # Etat du portefeuille virtuel
    cash_avail = float(initial_capital)
    shares: dict[str, int] = {}
    pending_t2: list[tuple[date, float]] = []
    # File d'ordres planifies : list[(exec_idx, ref_idx, target_weights, buy_only)]
    scheduled_orders: list[tuple[int, int, dict[str, float], bool]] = []

    # Etats internes de strategie (hysteresis & suivi)
    trend_in_market: bool | None = None
    prev_sat: str | None = None
    last_decided_equity_weights: dict[str, float] = {}
    has_initialized = False

    nav_list = np.empty(len(eval_indices), dtype=float)
    exposure_list = np.empty(len(eval_indices), dtype=float)
    estr_exp_list = np.empty(len(eval_indices), dtype=float)
    decision_records: list[dict] = []

    total_fees = 0.0
    total_divs = 0.0
    order_count = 0
    blocked_min = 0
    blocked_int = 0

    def _apply_cash_mode(eq_weights: dict[str, float]) -> dict[str, float]:
        """Ajoute l'allocation defensive XEON.DE si cash_mode == 'cash_estr'."""
        out = {k: float(v) for k, v in eq_weights.items() if float(v) > 1e-9}
        if strategy == "CASH_EUR":
            return {}
        if strategy == "ESTR_BH":
            return {col.ESTR_PROXY: 1.0}
        if cash_mode == "cash_estr":
            rem = max(0.0, 1.0 - sum(out.values()))
            if rem > 1e-6:
                out[col.ESTR_PROXY] = rem
        return out

    def _current_weights_at(ref_idx: int) -> tuple[dict[str, float], float]:
        pend = sum(a for _, a in pending_t2)
        pos_vals = {}
        total_pos = 0.0
        for sym, q in shares.items():
            if q > 0:
                px = float(closes[sym].iloc[ref_idx])
                if np.isfinite(px) and px > 0:
                    val = q * px
                    pos_vals[sym] = val
                    total_pos += val
        eq = cash_avail + pend + total_pos
        if eq <= 1e-9:
            return {}, 0.0
        return {sym: val / eq for sym, val in pos_vals.items()}, eq

    def _evaluate_decision(dec_idx: int, is_init: bool) -> dict[str, float] | None:
        nonlocal trend_in_market, prev_sat, last_decided_equity_weights
        cur_w, _ = _current_weights_at(dec_idx)
        cw8_cur_w = cur_w.get(col.PEA_BENCH, 0.0)

        if strategy == "CW8_BH":
            if is_init:
                return _apply_cash_mode({col.PEA_BENCH: 1.0})
            return None

        if strategy == "CASH_EUR":
            return None

        if strategy == "ESTR_BH":
            if is_init:
                return {col.ESTR_PROXY: 1.0}
            return None

        if strategy == "EW_PEA_16Y":
            if not is_init and dec_idx not in year_ends:
                return None
            elig_syms = [s for s in eq_universe if bool(eligible_df[s].iloc[dec_idx])]
            if not elig_syms:
                elig_syms = [col.PEA_BENCH]
            w_eq = {s: 1.0 / len(elig_syms) for s in elig_syms}
            return _apply_cash_mode(w_eq)

        if strategy == "CW8_TREND_200":
            if not is_init and dec_idx not in month_ends:
                return None
            px = float(adj_closes[col.PEA_BENCH].iloc[dec_idx])
            sma = float(feats["sma200"][dec_idx])
            if not np.isfinite(sma) or sma <= 0:
                new_in = True
            elif trend_in_market is None:
                new_in = px >= sma
            elif trend_in_market:
                new_in = not (px < TREND_EXIT_MULT * sma)
            else:
                new_in = px > TREND_ENTER_MULT * sma
            changed = (trend_in_market is None) or (new_in != trend_in_market)
            trend_in_market = new_in
            if not is_init and not changed:
                return None
            w_eq = {col.PEA_BENCH: 1.0} if new_in else {}
            return _apply_cash_mode(w_eq)

        if strategy == "CW8_VOL_OVERLAY":
            if not is_init and dec_idx not in month_ends:
                return None
            v20 = float(feats["vol20"][dec_idx])
            v60 = float(feats["vol60"][dec_idx])
            if not np.isfinite(v20) or not np.isfinite(v60):
                w_tgt = 1.0
            else:
                v_blend = max(0.5 * v60 + 0.5 * v20, 0.05)
                w_tgt = float(np.clip(vol_tgt / v_blend, VOL_OVERLAY_FLOOR, 1.0))
            if not is_init and abs(w_tgt - cw8_cur_w) < vol_db:
                return None
            return _apply_cash_mode({col.PEA_BENCH: w_tgt})

        if strategy == "CORE_SATELLITE_PEA":
            if not is_init and dec_idx not in month_ends:
                return None
            new_sat = _select_satellite_hysteresis(
                sat_mom_df.iloc[dec_idx], eligible_df.iloc[dec_idx], prev_sat, sat_pool
            )
            sat_changed = (new_sat != prev_sat)
            cur_sat_w = cur_w.get(new_sat, 0.0) if new_sat is not None else 0.0
            core_drift = abs(CORE_TARGET_WEIGHT - cw8_cur_w)
            sat_drift = abs((SAT_TARGET_WEIGHT if new_sat is not None else 0.0) - cur_sat_w)

            if not is_init and (not sat_changed) and (core_drift < CORE_DEADBAND) and (sat_drift < CORE_DEADBAND):
                return None

            # Si le coeur ne depasse pas la bande morte de 15 % hors init, conserver son poids courant
            # (evite tout churn inutile sur CW8 lors d'une rotation du seul satellite 30 %)
            if not is_init and core_drift < CORE_DEADBAND:
                core_w = float(np.clip(cw8_cur_w, 0.55, 0.85))
                sat_w = max(0.0, min(SAT_TARGET_WEIGHT, 1.0 - core_w))
            else:
                core_w = CORE_TARGET_WEIGHT
                sat_w = SAT_TARGET_WEIGHT

            prev_sat = new_sat
            w_eq = {col.PEA_BENCH: core_w}
            if new_sat is not None and sat_w > 1e-6:
                w_eq[new_sat] = sat_w
            return _apply_cash_mode(w_eq)

        if strategy == "RP_VOL_Q":
            if not is_init and dec_idx not in quarter_ends:
                return None
            elig_syms = [s for s in eq_universe if bool(eligible_df[s].iloc[dec_idx])]
            if not elig_syms:
                elig_syms = [col.PEA_BENCH]
            vols = []
            for s in elig_syms:
                v = float(vol60_df[s].iloc[dec_idx])
                vols.append(v if (np.isfinite(v) and v > 0.05) else 0.20)
            inv_v = 1.0 / np.array(vols, dtype=float)
            w_arr = inv_v / np.sum(inv_v)
            w_eq = {s: float(w_arr[k]) for k, s in enumerate(elig_syms)}
            if not is_init:
                all_keys = set(w_eq.keys()) | {k for k in cur_w.keys() if k != col.ESTR_PROXY}
                max_drift = max(abs(w_eq.get(k, 0.0) - cur_w.get(k, 0.0)) for k in all_keys)
                if max_drift < RP_Q_DEADBAND:
                    return None
            return _apply_cash_mode(w_eq)

        if strategy == "ML_REGIME_WF":
            if not is_init and dec_idx not in month_ends:
                return None
            p_stress = ml_probs.get(dec_idx)
            if p_stress is None:
                # Calcul a la volee strictement causal si init_dec n'etait pas une fin de mois
                model = mlr.fit_logistic_l2_purged(feats["X"], feats["y_stress"], decision_idx=dec_idx)
                p_stress = mlr.predict_stress_prob(model, feats["X"][dec_idx])
            w_tgt = mlr.stress_prob_to_cw8_weight(p_stress)
            if not is_init and abs(w_tgt - cw8_cur_w) < ml_db:
                return None
            decision_records.append(
                {
                    "date": dates[dec_idx].strftime("%Y-%m-%d"),
                    "p_stress": round(float(p_stress), 5),
                    "target_cw8": round(w_tgt, 4),
                    "prev_cw8": round(cw8_cur_w, 4),
                }
            )
            return _apply_cash_mode({col.PEA_BENCH: w_tgt})

        raise ValueError(f"Strategie inconnue : {strategy}")

    # Decision initiale a la veille du premier jour d'evaluation (causal <= first_eval - 1)
    init_target = _evaluate_decision(init_dec, is_init=True)
    has_initialized = True
    if init_target is not None:
        init_exec = min(last_eval, init_dec + delay)
        if init_exec < first_eval:
            init_exec = first_eval
        scheduled_orders.append((init_exec, init_dec, init_target, False))

    for pos, t in enumerate(eval_indices):
        d_cur = dates[t].date()

        # 1. Reglement T+2 Euronext
        still_pending: list[tuple[date, float]] = []
        for s_date, amt in pending_t2:
            if s_date <= d_cur:
                cash_avail += amt
            else:
                still_pending.append((s_date, amt))
        pending_t2 = still_pending

        # 2. Dividendes PEA (0 % impot interne)
        for sym, qty in list(shares.items()):
            if qty > 0:
                div = float(dividends[sym].iloc[t])
                if div > 0.0:
                    div_cash = qty * div
                    cash_avail += div_cash
                    total_divs += div_cash

        # 3. Execution des ordres planifies pour l'ouverture `t`
        due_now = [o for o in scheduled_orders if o[0] <= t]
        scheduled_orders = [o for o in scheduled_orders if o[0] > t]

        if due_now:
            # En cas de chevauchement rare, on execute la cible la plus recente
            _, ref_idx, target_w, buy_only = due_now[-1]
            # Garde anti-fuite : ref_idx strictement < t
            ref_idx = min(ref_idx, t - 1)
            pend_sum = sum(a for _, a in pending_t2)
            equity_ref = cash_avail + pend_sum + sum(
                q * float(closes[sym].iloc[ref_idx]) for sym, q in shares.items() if q > 0
            )

            all_syms = sorted(set(shares.keys()) | set(target_w.keys()))
            sells: list[tuple[str, int, bool]] = []
            buys: list[tuple[str, float]] = []

            for sym in all_syms:
                cur_q = shares.get(sym, 0)
                ref_px = float(closes[sym].iloc[ref_idx])
                if not np.isfinite(ref_px) or ref_px <= 0:
                    continue
                tgt_w = float(target_w.get(sym, 0.0))
                delta_val = tgt_w * equity_ref - cur_q * ref_px

                if not buy_only:
                    if tgt_w <= 1e-9 and cur_q > 0:
                        sells.append((sym, cur_q, True))
                    elif delta_val <= -MIN_ORDER_EUR and cur_q > 0:
                        q_s = min(cur_q, int(math.floor(abs(delta_val) / ref_px)))
                        if q_s > 0 and q_s * ref_px >= MIN_ORDER_EUR:
                            sells.append((sym, q_s, False))
                        elif q_s == 0:
                            blocked_int += 1
                        else:
                            blocked_min += 1

                if delta_val >= MIN_ORDER_EUR:
                    buys.append((sym, delta_val))
                elif delta_val > 1.0:
                    blocked_min += 1

            did_sell = False
            for sym, q_s, is_full in sells:
                px = float(opens[sym].iloc[t])
                if not np.isfinite(px) or px <= 0:
                    continue
                gross = q_s * px
                if not is_full and gross < MIN_ORDER_EUR:
                    blocked_min += 1
                    continue
                fee = gross * sell_rate
                net_p = gross - fee
                shares[sym] = shares.get(sym, 0) - q_s
                if shares[sym] <= 0:
                    shares.pop(sym, None)
                settle_d = add_euronext_trading_days(d_cur, SETTLEMENT_DAYS)
                pending_t2.append((settle_d, net_p))
                total_fees += fee
                order_count += 1
                did_sell = True

            # Si une vente a ete executee et qu'il y a des achats a financer (y compris XEON.DE <-> CW8.PA),
            # planifier un suivi achat-seul exactement apres reglement T+2
            if did_sell and buys:
                settle_idx = min(last_eval, t + SETTLEMENT_DAYS)
                if settle_idx > t:
                    scheduled_orders.append((settle_idx, t, target_w, True))

            if buys and cash_avail >= MIN_ORDER_EUR * (1.0 + buy_rate):
                total_req = sum(v for _, v in buys)
                scale_cash = min(1.0, (cash_avail * BUY_GAP_CUSHION) / total_req) if total_req > 0 else 0.0
                for sym, req_val in sorted(buys, key=lambda kv: -kv[1]):
                    budget = req_val * scale_cash
                    if budget < MIN_ORDER_EUR:
                        if req_val >= MIN_ORDER_EUR and cash_avail >= MIN_ORDER_EUR * (1.0 + buy_rate):
                            budget = min(req_val, cash_avail / (1.0 + buy_rate))
                        else:
                            blocked_min += 1
                            continue
                    ref_px = float(closes[sym].iloc[ref_idx])
                    px = float(opens[sym].iloc[t])
                    if not np.isfinite(px) or px <= 0:
                        continue
                    q_plan = int(math.floor(budget / (ref_px * (1.0 + buy_rate))))
                    q_max = int(math.floor(cash_avail / (px * (1.0 + buy_rate))))
                    q_exec = min(q_plan, q_max)
                    if q_exec <= 0:
                        blocked_int += 1
                        continue
                    gross = q_exec * px
                    if gross < MIN_ORDER_EUR:
                        if (q_exec + 1) <= q_max and (q_exec + 1) * px <= req_val * 1.15:
                            q_exec += 1
                            gross = q_exec * px
                        else:
                            blocked_min += 1
                            continue
                    fee = gross * buy_rate
                    if gross + fee > cash_avail + 1e-9:
                        continue
                    cash_avail -= gross + fee
                    shares[sym] = shares.get(sym, 0) + q_exec
                    total_fees += fee
                    order_count += 1

        # 4. Valorisation cloture `t`
        pend_sum = sum(a for _, a in pending_t2)
        eq_val = 0.0
        estr_val = 0.0
        for sym, q in shares.items():
            if q > 0:
                px = float(closes[sym].iloc[t])
                val = q * px
                if sym == col.ESTR_PROXY:
                    estr_val += val
                else:
                    eq_val += val
        nav = cash_avail + pend_sum + eq_val + estr_val
        nav_list[pos] = nav
        exposure_list[pos] = eq_val / nav if nav > 1e-9 else 0.0
        estr_exp_list[pos] = estr_val / nav if nav > 1e-9 else 0.0

        # 5. Decision en cloture `t` (executee a `t + delay`, strictement futur)
        if t < last_eval:
            new_target = _evaluate_decision(t, is_init=False)
            if new_target is not None:
                exec_idx = t + delay
                if exec_idx <= last_eval:
                    scheduled_orders.append((exec_idx, t, new_target, False))

    metrics = st29.compute_series_metrics(
        nav_list, initial_capital=initial_capital, fees_eur=total_fees, orders=order_count
    )
    metrics.update(
        {
            "strategy": strategy,
            "capital": float(initial_capital),
            "fee_profile": fee_profile_name,
            "cash_mode": cash_mode,
            "fees_eur": round(total_fees, 2),
            "dividends_eur": round(total_divs, 2),
            "orders": int(order_count),
            "avg_exposure": round(float(np.mean(exposure_list)), 4),
            "avg_estr_exposure": round(float(np.mean(estr_exp_list)), 4),
            "blocked_min_order": int(blocked_min),
            "blocked_integer_share": int(blocked_int),
        }
    )

    return {
        "metrics": metrics,
        "dates": dates[eval_indices],
        "nav": nav_list,
        "exposure": exposure_list,
        "estr_exposure": estr_exp_list,
        "decision_records": decision_records,
    }


def run_causality_gate(dataset: dict) -> dict:
    """Porte automatisee anti-look-ahead (tolerance exacte 0.0) :
    1) Perturber TOUTES les donnees apres 2021-06-30 -> diff == 0.0 sur tous les poids,
       probabilites p_stress, signaux et NAV de ML_REGIME_WF <= 2021-06-30.
    2) Perturber les series macro US (^VIX, ^TNX, ^IRX) du jour t -> diff == 0.0 sur
       les features et signaux Euronext du jour t.
    """
    cut_date = "2021-06-30"
    cut_ts = pd.Timestamp(cut_date)

    # Base run (2011-2026)
    sig_base = precompute_signals_v29(dataset)
    res_base = simulate_strategy_v29(
        dataset, sig_base, "ML_REGIME_WF", "2011-01-03", "2026-12-28",
        initial_capital=10000.0, fee_profile_name="bourso_markets", cash_mode="cash_estr",
    )

    # 1. Perturbation future stricte (> 2021-06-30)
    ds_pert = {
        k: (v.copy() if isinstance(v, pd.DataFrame) else v)
        for k, v in dataset.items()
    }
    fut_mask = ds_pert["dates"] > cut_ts
    for key in ("open", "close", "adj_close"):
        df_c = ds_pert[key].copy()
        df_c.loc[fut_mask] = df_c.loc[fut_mask] * 1.73
        ds_pert[key] = df_c
    mac_c = ds_pert["macro"].copy()
    mac_c.loc[fut_mask] = mac_c.loc[fut_mask] * 2.5 + 15.0
    ds_pert["macro"] = mac_c

    sig_pert = precompute_signals_v29(ds_pert)
    res_pert = simulate_strategy_v29(
        ds_pert, sig_pert, "ML_REGIME_WF", "2011-01-03", "2026-12-28",
        initial_capital=10000.0, fee_profile_name="bourso_markets", cash_mode="cash_estr",
    )

    # Comparaison stricte <= 2021-06-30
    le_mask = res_base["dates"] <= cut_ts
    max_nav_diff = float(np.max(np.abs(res_base["nav"][le_mask] - res_pert["nav"][le_mask])))
    max_exp_diff = float(np.max(np.abs(res_base["exposure"][le_mask] - res_pert["exposure"][le_mask])))

    prob_diffs = []
    for idx, p0 in sig_base["ml_probs"].items():
        if dataset["dates"][idx] <= cut_ts:
            p1 = sig_pert["ml_probs"].get(idx, np.nan)
            prob_diffs.append(abs(p0 - p1))
    max_prob_diff = float(max(prob_diffs)) if prob_diffs else 0.0

    # 2. Perturbation macro US meme jour `t` via align_causal_macro
    cal_idx = dataset["dates"]
    test_t_idx = int(np.searchsorted(cal_idx, pd.Timestamp("2024-03-15")))
    test_t_date = cal_idx[test_t_idx]

    vix_raw = pd.read_csv(col.PRIVE / col.safe_filename("^VIX"), parse_dates=["date"]).set_index("date")["close"].sort_index()
    tnx_raw = pd.read_csv(col.PRIVE / col.safe_filename("^TNX"), parse_dates=["date"]).set_index("date")["close"].sort_index()
    irx_raw = pd.read_csv(col.PRIVE / col.safe_filename("^IRX"), parse_dates=["date"]).set_index("date")["close"].sort_index()

    vix_raw_pert = vix_raw.copy()
    tnx_raw_pert = tnx_raw.copy()
    irx_raw_pert = irx_raw.copy()
    # Perturbation massive exactement a la date Euronext test_t_date (et apres)
    vix_raw_pert.loc[vix_raw_pert.index == test_t_date] = 999.0
    tnx_raw_pert.loc[tnx_raw_pert.index == test_t_date] = 50.0
    irx_raw_pert.loc[irx_raw_pert.index == test_t_date] = 0.0

    vix_0, _ = col.align_causal_macro(cal_idx, vix_raw, "vix_lag1")
    vix_1, _ = col.align_causal_macro(cal_idx, vix_raw_pert, "vix_lag1")
    tnx_0, _ = col.align_causal_macro(cal_idx, tnx_raw, "tnx_lag1")
    tnx_1, _ = col.align_causal_macro(cal_idx, tnx_raw_pert, "tnx_lag1")
    irx_0, _ = col.align_causal_macro(cal_idx, irx_raw, "irx_lag1")
    irx_1, _ = col.align_causal_macro(cal_idx, irx_raw_pert, "irx_lag1")

    same_day_macro_diff = float(
        max(
            abs(vix_0.iloc[test_t_idx] - vix_1.iloc[test_t_idx]),
            abs(tnx_0.iloc[test_t_idx] - tnx_1.iloc[test_t_idx]),
            abs(irx_0.iloc[test_t_idx] - irx_1.iloc[test_t_idx]),
        )
    )

    passed = (
        max_nav_diff == 0.0
        and max_exp_diff == 0.0
        and max_prob_diff == 0.0
        and same_day_macro_diff == 0.0
    )
    return {
        "cut_date": cut_date,
        "same_day_us_macro_test_date": test_t_date.strftime("%Y-%m-%d"),
        "max_nav_diff_upto_cut_eur": max_nav_diff,
        "max_weight_diff_upto_cut": max_exp_diff,
        "max_ml_prob_diff_upto_cut": max_prob_diff,
        "same_day_us_macro_diff": same_day_macro_diff,
        "passed": passed,
    }


def _downsample_curve(dates: pd.DatetimeIndex, nav: np.ndarray, max_points: int = 240) -> tuple[list[str], list[float]]:
    n = len(dates)
    if n <= max_points:
        idxs = np.arange(n)
    else:
        idxs = np.unique(np.round(np.linspace(0, n - 1, max_points)).astype(int))
    return [dates[i].strftime("%Y-%m-%d") for i in idxs], [round(float(nav[i]), 2) for i in idxs]


def run_full_validation_v29(dataset: dict | None = None) -> dict:
    """Execute l'etude complete V2.9 sur 4 fenetres x 2 modes cash x 3 baremes x 2 capitaux."""
    plan_hash = col.verify_plan_freeze()
    if dataset is None:
        dataset = col.load_aligned_dataset()

    signals = precompute_signals_v29(dataset)
    causality = run_causality_gate(dataset)
    if not causality["passed"]:
        raise AssertionError(f"ECHEC PORTE DE CAUSALITE V2.9 : {causality}")

    perf_rows: list[dict] = []
    curves_store: dict = {}
    nav_cache: dict[tuple[str, str, float, str, str], dict] = {}

    for win_id, win_meta in WINDOWS.items():
        curves_store[win_id] = {}
        for cmode in CASH_MODES:
            curves_store[win_id][cmode] = {}
            for cap in CAPITALS:
                cap_k = str(int(cap))
                curves_store[win_id][cmode][cap_k] = {}
                for fee_name in FEE_PROFILES.keys():
                    curves_store[win_id][cmode][cap_k][fee_name] = {"dates": [], "series": {}}
                    cw8_res = simulate_strategy_v29(
                        dataset, signals, "CW8_BH", win_meta["start"], win_meta["end"],
                        initial_capital=cap, fee_profile_name=fee_name, cash_mode=cmode,
                    )
                    cw8_cagr = cw8_res["metrics"]["cagr"]
                    cw8_dd = cw8_res["metrics"]["max_dd"]

                    for strat in ALL_STRATEGIES:
                        if strat == "CW8_BH":
                            res = cw8_res
                        else:
                            res = simulate_strategy_v29(
                                dataset, signals, strat, win_meta["start"], win_meta["end"],
                                initial_capital=cap, fee_profile_name=fee_name, cash_mode=cmode,
                            )
                        nav_cache[(win_id, cmode, cap, fee_name, strat)] = res
                        m = dict(res["metrics"])
                        m["window_id"] = win_id
                        m["window_label"] = win_meta["label"]
                        m["window_tag"] = win_meta["tag"]
                        m["excess_cagr_vs_cw8"] = round(m["cagr"] - cw8_cagr, 6)
                        m["max_dd_reduction_vs_cw8"] = round(cw8_dd - m["max_dd"], 6)
                        perf_rows.append(m)

                        if strat != "CASH_EUR":
                            d_sub, n_sub = _downsample_curve(res["dates"], res["nav"], max_points=220)
                            if not curves_store[win_id][cmode][cap_k][fee_name]["dates"]:
                                curves_store[win_id][cmode][cap_k][fee_name]["dates"] = d_sub
                            curves_store[win_id][cmode][cap_k][fee_name]["series"][strat] = n_sub

    # Audit univers 7 ETF 2015-2026 (eligibilite complete ESE/PUST/RS2K a partir de 2015-05-15)
    audit_7etf_rows = []
    for cmode in CASH_MODES:
        cw8_15 = simulate_strategy_v29(
            dataset, signals, "CW8_BH", "2015-06-01", "2026-12-28",
            initial_capital=10000.0, fee_profile_name="bourso_markets", cash_mode=cmode,
        )
        for strat in ("CW8_BH", "CORE_SATELLITE_PEA", "RP_VOL_Q", "EW_PEA_16Y"):
            res = cw8_15 if strat == "CW8_BH" else simulate_strategy_v29(
                dataset, signals, strat, "2015-06-01", "2026-12-28",
                initial_capital=10000.0, fee_profile_name="bourso_markets", cash_mode=cmode,
            )
            m = dict(res["metrics"])
            m["window_id"] = "2015_2026_7ETF"
            m["excess_cagr_vs_cw8"] = round(m["cagr"] - cw8_15["metrics"]["cagr"], 6)
            audit_7etf_rows.append(m)

    # Statistiques anti-biais (Bootstrap 5000 + White RC + Holm + DSR N=5 & N=20)
    # sur 10 000 EUR BoursoMarkets pour TOUTES les 4 fenetres x 2 cash modes
    stats_by_window: dict = {}
    stats_flat_rows: list[dict] = []
    for win_id in WINDOWS.keys():
        stats_by_window[win_id] = {}
        for cmode in CASH_MODES:
            bench_res = nav_cache[(win_id, cmode, 10000.0, "bourso_markets", "CW8_BH")]
            bench_ret = st29.compute_daily_returns(bench_res["nav"], 10000.0)
            strat_rets = {}
            stress_surv = {}
            cw8_stress_cagr = nav_cache[(win_id, cmode, 10000.0, "stress", "CW8_BH")]["metrics"]["cagr"]
            for s in ACTIVE_STRATEGIES:
                s_res = nav_cache[(win_id, cmode, 10000.0, "bourso_markets", s)]
                strat_rets[s] = st29.compute_daily_returns(s_res["nav"], 10000.0)
                s_stress_cagr = nav_cache[(win_id, cmode, 10000.0, "stress", s)]["metrics"]["cagr"]
                stress_surv[s] = bool(s_stress_cagr > cw8_stress_cagr)

            st_res = st29.evaluate_panel_bootstrap_and_wrc(
                strat_rets, bench_ret, stress_surv, window_id=win_id
            )
            stats_by_window[win_id][cmode] = st_res
            for row in st_res["strategies"]:
                flat = dict(row)
                flat["window_id"] = win_id
                flat["cash_mode"] = cmode
                flat["white_rc_max_t"] = st_res["white_rc_max_t"]
                stats_flat_rows.append(flat)

    # Comparaison directe rotation & frais vs V2.8 (2020-2026, 10 000 EUR BoursoMarkets)
    v28_path = WORK / "QuantLab_PEA_Bourso_V2_8" / "performances_pea_oos.csv"
    v28_ref = []
    if v28_path.is_file():
        df28 = pd.read_csv(v28_path)
        sub28 = df28[(df28["capital"] == 10000) & (df28["fee_profile"] == "bourso_markets")]
        for _, r in sub28.iterrows():
            v28_ref.append(
                {
                    "version": "V2.8",
                    "strategy": str(r["strategy"]),
                    "final": round(float(r["final"]), 2),
                    "cagr": round(float(r["cagr"]), 6),
                    "sharpe": round(float(r["sharpe"]), 4) if pd.notna(r["sharpe"]) else None,
                    "max_dd": round(float(r["max_dd"]), 6),
                    "calmar": round(float(r["calmar"]), 4) if pd.notna(r["calmar"]) else None,
                    "fees_eur": round(float(r["fees_eur"]), 2),
                    "orders": int(r["orders"]),
                    "avg_exposure": round(float(r["avg_exposure"]), 4),
                }
            )

    # Export CSV
    pd.DataFrame(perf_rows).to_csv(ROOT / "performances_v29.csv", index=False)
    pd.DataFrame(stats_flat_rows).to_csv(ROOT / "stats_v29.csv", index=False)

    # Bilan global honnete
    any_real_money_validated = any(r["validated_for_real_money"] for r in stats_flat_rows)
    any_stat_pass = any(r["verdict"] != "INCONCLUSIF" for r in stats_flat_rows)
    if any_real_money_validated:
        global_verdict = "VALIDÉE"
    elif any_stat_pass:
        global_verdict = "SIGNAUX ENCOURAGEANTS — VALIDATION PROSPECTIVE OBLIGATOIRE (NO-GO ARGENT RÉEL)"
    else:
        global_verdict = "INCONCLUSIF — NO-GO ARGENT RÉEL (RÉDUCTION ROTATION & DRAWDOWN CONFIRMÉE)"

    # Timeline probabilites ML_REGIME_WF pour graphiques & interface
    ml_timeline = [
        {
            "date": item["decision_date"],
            "p_stress": item["p_stress"],
            "raw_cw8_weight": item["raw_cw8_weight"],
            "n_train": item["n_train"],
            "train_brier": item["train_brier"],
        }
        for item in signals["ml_logs"]
    ]

    summary = {
        "version": "V2.9",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "plan_v29_sha256": plan_hash,
        "dataset_span": {
            "start": dataset["dates"].min().strftime("%Y-%m-%d"),
            "end": dataset["dates"].max().strftime("%Y-%m-%d"),
            "sessions": int(len(dataset["dates"])),
            "first_eligible_dates": dataset["first_eligible_dates"],
        },
        "windows": WINDOWS,
        "fee_profiles": FEE_PROFILES,
        "cash_modes": CASH_MODES,
        "global_verdict": global_verdict,
        "validated_for_real_money_count": sum(1 for r in stats_flat_rows if r["validated_for_real_money"]),
        "total_active_strategies": len(ACTIVE_STRATEGIES),
        "causality_gate": causality,
        "performances": perf_rows,
        "stats_by_window": stats_by_window,
        "audit_7etf_2015_2026": audit_7etf_rows,
        "v28_reference_2020_2026": v28_ref,
        "ml_timeline": ml_timeline,
        "curves": curves_store,
    }
    (ROOT / "validation_v29.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    summary = run_full_validation_v29()
    print(f"Validation V2.9 OK | Verdict : {summary['global_verdict']}")
    print(f"Porte causalite : {summary['causality_gate']}")
    print("\n=== RESUME 10 000 EUR BoursoMarkets (cash_estr vs cash_0pct) ===")
    df = pd.DataFrame(summary["performances"])
    for win_id in ("2011_2015", "2020_2026", "2011_2026"):
        print(f"\n--- Fenetre {win_id} ({WINDOWS[win_id]['label']}) ---")
        for cmode in ("cash_0pct", "cash_estr"):
            sub = df[(df["window_id"] == win_id) & (df["capital"] == 10000.0) & (df["fee_profile"] == "bourso_markets") & (df["cash_mode"] == cmode)]
            print(f"  [{cmode}]")
            for _, r in sub.iterrows():
                sh = f"{r['sharpe']:.2f}" if pd.notna(r["sharpe"]) else "  — "
                cm = f"{r['calmar']:.2f}" if pd.notna(r["calmar"]) else "  — "
                print(
                    f"    {r['strategy']:20s} | Final={r['final']:9.2f} EUR | CAGR={r['cagr']*100:6.2f}% | "
                    f"Sharpe={sh} | DD={r['max_dd']*100:5.2f}% | Calmar={cm} | Frais={r['fees_eur']:6.2f} EUR | Ordres={int(r['orders']):3d}"
                )
        st_e = summary["stats_by_window"][win_id]["cash_estr"]
        print(f"  Stats (cash_estr) : White RC p={st_e['white_rc_p']:.4f} (max_t={st_e['white_rc_max_t']:.3f})")
        for r in st_e["strategies"]:
            print(
                f"    {r['strategy']:20s} | exc={r['excess_ann_vs_cw8']*100:+6.2f}% | p_raw={r['p_raw_vs_cw8']:.4f} | "
                f"p_holm={r['p_holm']:.4f} | DSR5={r['dsr_n5']:.3f} | DSR20={r['dsr_n20']:.3f} | dDD={r['max_dd_diff_vs_cw8']*100:+6.2f}% | {r['verdict']}"
            )


if __name__ == "__main__":
    main()
