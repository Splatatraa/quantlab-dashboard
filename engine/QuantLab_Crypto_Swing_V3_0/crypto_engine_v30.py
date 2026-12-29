"""QuantLab V3.0 - Moteur Spot Crypto EUR (100 EUR & 1 000 EUR) & 5 Strategies Daily/Weekly.

Physique d'execution Spot EUR realiste (Long-Only strict, ZERO levier, ZERO short) :
- Quantites fractionnaires au pas de 1e-6 (arrondi inferieur), ordre minimum 5,00 EUR
  (liquidation totale toujours autorisee).
- Reglement T+0 instantane.
- Signaux calcules a Close[t], executes a Open[t + delay] (delay=1 en base/standard, delay=2 en stress).
- Stop-loss intrajournalier realiste :
    * Declenche si Low[t] <= stop_price (stop fige strictement a Close[t-1] -> ZERO biais d'ordre H/L !)
    * Rempli a Open[t] si Open[t] < stop_price (gap baissier), sinon a stop_price
      (ou a Low[t] en profil stress).
    * Trailing stop mis a jour strictement a Close[t] pour le jour t+1.
- 3 Profils de frais par cote (achat et vente) :
    * spot_pro      : 0,15 % par cote (0,10 % frais + 0,05 % demi-spread)
    * spot_standard : 0,31 % par cote (0,26 % taker + 0,05 % spread)
    * stress        : 0,30 % par cote + retard J+2 + stop execute au Low[t]
- 5 Strategies pre-enregistrees (parametres figes dans PLAN_V30.md) + 3 Benchmarks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import collecte_crypto_v30 as col
import ml_crypto_v30 as mlc

QTY_STEP = 1e-6
MIN_ORDER_EUR = 5.0
TRADING_DAYS_CRYPTO = 365.0

FEE_PROFILES = {
    "spot_pro": {
        "label": "Spot Pro (0,15 % / côté)",
        "fee_rate": 0.0015,
        "signal_delay": 1,
        "stop_at_low": False,
    },
    "spot_standard": {
        "label": "Spot Standard (0,31 % / côté)",
        "fee_rate": 0.0031,
        "signal_delay": 1,
        "stop_at_low": False,
    },
    "stress": {
        "label": "Stress ×2 + J+2 + Stop au Low",
        "fee_rate": 0.0030,
        "signal_delay": 2,
        "stop_at_low": True,
    },
}

ACTIVE_STRATEGIES = [
    "DONCHIAN_DAILY",
    "EMA_TREND_DAILY",
    "WEEKLY_MOMENTUM_TOP2",
    "RSI_PULLBACK_DAILY",
    "ML_CRYPTO_SWING_WF",
]

BENCHMARKS = [
    "BTC_BH",
    "EW_CRYPTO_BH",
    "CASH_EUR",
]

ALL_STRATEGIES = ACTIVE_STRATEGIES + BENCHMARKS

STRATEGY_MAX_SLOTS = {
    "DONCHIAN_DAILY": 3,
    "EMA_TREND_DAILY": 2,
    "WEEKLY_MOMENTUM_TOP2": 2,
    "RSI_PULLBACK_DAILY": 2,
    "ML_CRYPTO_SWING_WF": 2,
}

WINDOWS = {
    "is_2019_2021": {
        "label": "In-Sample Référence 2019–2021 (3 ans)",
        "start": "2019-01-01",
        "end": "2021-12-31",
    },
    "oos_2022_2026": {
        "label": "Holdout OOS Vierge 2022–2026 (5 ans)",
        "start": "2022-01-01",
        "end": "2026-12-28",
    },
    "full_2019_2026": {
        "label": "Complet 2019–2026 (8 ans)",
        "start": "2019-01-01",
        "end": "2026-12-28",
    },
}


@dataclass
class Position:
    symbol: str
    qty: float
    entry_idx: int
    entry_date: str
    entry_price: float
    entry_gross: float
    entry_fee: float
    entry_reason: str
    peak_close: float
    stop_price: float | None = None
    stop_kind: str = "NONE"


def floor_qty(raw_qty: float) -> float:
    if raw_qty <= 0.0 or not math.isfinite(raw_qty):
        return 0.0
    return math.floor(raw_qty / QTY_STEP + 1e-12) * QTY_STEP


def precompute_indicators(dataset: dict, include_ml: bool = True) -> dict:
    """Precalcule tous les indicateurs strictement causaux pour les 8 paires EUR."""
    dates = dataset["dates"]
    symbols = dataset["symbols"]
    opens = dataset["open"]
    highs = dataset["high"]
    lows = dataset["low"]
    closes = dataset["close"]
    eligible = dataset["eligible"]

    ind = {
        "sma50": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "sma100": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "ema20": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "ema50": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "atr14": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "rsi7": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "high20_prev": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "low10_prev": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "ret30": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "vol30": pd.DataFrame(index=dates, columns=symbols, dtype=float),
        "mom30_score": pd.DataFrame(index=dates, columns=symbols, dtype=float),
    }

    for sym in symbols:
        c = closes[sym]
        h = highs[sym]
        l = lows[sym]
        daily_ret = c.pct_change(fill_method=None)

        ind["sma50"][sym] = c.rolling(50, min_periods=50).mean()
        ind["sma100"][sym] = c.rolling(100, min_periods=100).mean()
        ind["ema20"][sym] = c.ewm(span=20, min_periods=20, adjust=False).mean()
        ind["ema50"][sym] = c.ewm(span=50, min_periods=50, adjust=False).mean()
        ind["atr14"][sym] = mlc.compute_atr_wilder(h, l, c, period=14)
        ind["rsi7"][sym] = mlc.compute_rsi_wilder(c, period=7)
        # Strictement [t-20 .. t-1] et [t-10 .. t-1] via shift(1) !
        ind["high20_prev"][sym] = h.shift(1).rolling(20, min_periods=20).max()
        ind["low10_prev"][sym] = l.shift(1).rolling(10, min_periods=10).min()

        r30 = c / c.shift(30) - 1.0
        v30 = daily_ret.rolling(30, min_periods=30).std(ddof=1) * math.sqrt(TRADING_DAYS_CRYPTO)
        ind["ret30"][sym] = r30
        ind["vol30"][sym] = v30
        ind["mom30_score"][sym] = r30 / v30.clip(lower=0.05)

    ml_out = None
    if include_ml:
        panel = mlc.build_causal_ml_panel(dataset)
        ml_out = mlc.compute_walkforward_probabilities(panel, start_date="2018-12-31")

    return {
        "indicators": ind,
        "ml": ml_out,
        "eligible": eligible,
    }


def _initial_stop_for(
    strategy: str,
    entry_price: float,
    atr_prev: float,
) -> tuple[float | None, str]:
    if strategy == "DONCHIAN_DAILY":
        if math.isfinite(atr_prev) and atr_prev > 0:
            return max(0.0, entry_price - 2.5 * atr_prev), "ATR_2.5x"
        return None, "NONE"
    if strategy == "EMA_TREND_DAILY":
        if math.isfinite(atr_prev) and atr_prev > 0:
            return max(0.0, entry_price - 3.0 * atr_prev), "ATR_3.0x"
        return None, "NONE"
    if strategy == "WEEKLY_MOMENTUM_TOP2":
        return entry_price * 0.85, "TRAIL_15PCT"
    if strategy == "RSI_PULLBACK_DAILY":
        return entry_price * 0.88, "FIXED_12PCT"
    if strategy == "ML_CRYPTO_SWING_WF":
        if math.isfinite(atr_prev) and atr_prev > 0:
            return max(0.0, entry_price - 2.5 * atr_prev), "ATR_2.5x"
        return None, "NONE"
    return None, "NONE"


def _update_trailing_stop_at_close(
    strategy: str,
    pos: Position,
    close_px: float,
    atr_today: float,
) -> None:
    """Met a jour le trailing stop STRICTEMENT a Close[t] pour le jour t+1 (zero biais H/L)."""
    if close_px > pos.peak_close:
        pos.peak_close = close_px

    if strategy == "DONCHIAN_DAILY":
        if math.isfinite(atr_today) and atr_today > 0:
            cand = close_px - 2.5 * atr_today
            pos.stop_price = max(pos.stop_price, cand) if pos.stop_price is not None else max(0.0, cand)
    elif strategy == "EMA_TREND_DAILY":
        if math.isfinite(atr_today) and atr_today > 0:
            cand = close_px - 3.0 * atr_today
            pos.stop_price = max(pos.stop_price, cand) if pos.stop_price is not None else max(0.0, cand)
    elif strategy == "WEEKLY_MOMENTUM_TOP2":
        cand = pos.peak_close * 0.85
        pos.stop_price = max(pos.stop_price, cand) if pos.stop_price is not None else max(0.0, cand)
    elif strategy == "ML_CRYPTO_SWING_WF":
        if math.isfinite(atr_today) and atr_today > 0:
            cand = close_px - 2.5 * atr_today
            pos.stop_price = max(pos.stop_price, cand) if pos.stop_price is not None else max(0.0, cand)
    # RSI_PULLBACK_DAILY utilise un stop fixe -12 % (non trailing)


def _compute_trade_stats(trades: list[dict]) -> dict:
    n_trades = len(trades)
    if n_trades == 0:
        return {
            "closed_trades": 0,
            "win_rate": 0.0,
            "profit_factor": None,
            "expectancy_eur": 0.0,
            "avg_hold_days": 0.0,
            "avg_win_eur": 0.0,
            "avg_loss_eur": 0.0,
        }
    pnls = np.array([float(tr["net_pnl_eur"]) for tr in trades], dtype=float)
    holds = np.array([float(tr["hold_days"]) for tr in trades], dtype=float)
    wins = pnls[pnls > 0.0]
    losses = pnls[pnls <= 0.0]
    win_rate = float(len(wins) / n_trades)
    gross_profit = float(np.sum(wins)) if len(wins) else 0.0
    gross_loss = float(-np.sum(losses)) if len(losses) else 0.0
    profit_factor = round(gross_profit / gross_loss, 4) if gross_loss > 1e-9 else (99.99 if gross_profit > 0 else 0.0)
    return {
        "closed_trades": int(n_trades),
        "win_rate": round(win_rate, 4),
        "profit_factor": profit_factor,
        "expectancy_eur": round(float(np.mean(pnls)), 4),
        "avg_hold_days": round(float(np.mean(holds)), 2),
        "avg_win_eur": round(float(np.mean(wins)), 4) if len(wins) else 0.0,
        "avg_loss_eur": round(float(np.mean(losses)), 4) if len(losses) else 0.0,
    }


def run_strategy_backtest(
    dataset: dict,
    precomp: dict,
    strategy: str,
    start_date: str,
    end_date: str,
    initial_capital: float = 100.0,
    fee_profile: str = "spot_pro",
) -> dict:
    """Execute un backtest strictement causal sur [start_date, end_date] pour une strategie ou un benchmark."""
    if fee_profile not in FEE_PROFILES:
        raise ValueError(f"Profil de frais inconnu : {fee_profile}")
    if strategy not in ALL_STRATEGIES:
        raise ValueError(f"Strategie inconnue : {strategy}")

    prof = FEE_PROFILES[fee_profile]
    fee_rate = float(prof["fee_rate"])
    delay = int(prof["signal_delay"])
    stop_at_low = bool(prof["stop_at_low"])

    dates = dataset["dates"]
    symbols = dataset["symbols"]
    sym_to_i = {s: i for i, s in enumerate(symbols)}

    opens_np = dataset["open"].to_numpy(dtype=float)
    highs_np = dataset["high"].to_numpy(dtype=float)
    lows_np = dataset["low"].to_numpy(dtype=float)
    closes_np = dataset["close"].to_numpy(dtype=float)
    elig_np = dataset["eligible"].to_numpy(dtype=bool)

    ind = precomp["indicators"]
    sma50_np = ind["sma50"].to_numpy(dtype=float)
    sma100_np = ind["sma100"].to_numpy(dtype=float)
    ema20_np = ind["ema20"].to_numpy(dtype=float)
    ema50_np = ind["ema50"].to_numpy(dtype=float)
    atr14_np = ind["atr14"].to_numpy(dtype=float)
    rsi7_np = ind["rsi7"].to_numpy(dtype=float)
    high20_np = ind["high20_prev"].to_numpy(dtype=float)
    low10_np = ind["low10_prev"].to_numpy(dtype=float)
    ret30_np = ind["ret30"].to_numpy(dtype=float)
    mom30_np = ind["mom30_score"].to_numpy(dtype=float)
    ml_probs_np = precomp["ml"]["probs"] if precomp["ml"] is not None else None

    mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    eval_indices = np.where(mask)[0]
    if len(eval_indices) == 0:
        raise ValueError(f"Fenetre vide : {start_date} -> {end_date}")

    first_eval = int(eval_indices[0])
    last_eval = int(eval_indices[-1])

    cash = float(initial_capital)
    positions: dict[str, Position] = {}
    trades: list[dict] = []
    events: list[dict] = []
    total_fees = 0.0
    orders_count = 0
    max_slots = STRATEGY_MAX_SLOTS.get(strategy)
    max_slots_observed = 0

    # File d'ordres programmes : liste de dicts {exec_idx, ref_idx, action, symbol, target_budget, reason}
    scheduled_exits: dict[int, list[tuple[str, str]]] = {}
    scheduled_entries: dict[int, list[tuple[str, float, str, int]]] = {}
    scheduled_rebal: dict[int, tuple[dict[str, float], str, int]] = {}

    def _projected_held_at(current_idx: int, target_exec_idx: int) -> set[str]:
        """Projette exactement l'ensemble des symboles detenus a target_exec_idx
        en tenant compte de tous les ordres deja programmes sur (current_idx .. target_exec_idx]."""
        held = set(positions.keys())
        for future_idx in range(current_idx + 1, target_exec_idx + 1):
            for sym_ex, _ in scheduled_exits.get(future_idx, ()):
                held.discard(sym_ex)
            if future_idx in scheduled_rebal:
                rebal_w, _, _ = scheduled_rebal[future_idx]
                held = {s for s, w in rebal_w.items() if w > 1e-9}
            for sym_en, _, _, _ in scheduled_entries.get(future_idx, ()):
                held.add(sym_en)
        return held

    def _pending_exit_symbols(current_idx: int, target_exec_idx: int) -> set[str]:
        out: set[str] = set()
        for future_idx in range(current_idx + 1, target_exec_idx + 1):
            for sym_ex, _ in scheduled_exits.get(future_idx, ()):
                out.add(sym_ex)
        return out

    nav_arr = np.empty(len(eval_indices), dtype=float)
    exposure_arr = np.empty(len(eval_indices), dtype=float)
    eval_dates_iso: list[str] = []

    def _sell_position(sym: str, exec_px: float, t_idx: int, reason: str) -> None:
        nonlocal cash, total_fees, orders_count
        pos = positions.pop(sym, None)
        if pos is None or pos.qty <= 0.0:
            return
        gross = pos.qty * exec_px
        fee = gross * fee_rate
        net_proceeds = gross - fee
        cash += net_proceeds
        total_fees += fee
        orders_count += 1

        net_pnl = net_proceeds - (pos.entry_gross + pos.entry_fee)
        ret_pct = net_pnl / max(pos.entry_gross + pos.entry_fee, 1e-9)
        d_iso = dates[t_idx].date().isoformat()
        tr = {
            "symbol": sym,
            "entry_date": pos.entry_date,
            "exit_date": d_iso,
            "hold_days": int(t_idx - pos.entry_idx),
            "qty": round(pos.qty, 6),
            "entry_price_eur": round(pos.entry_price, 6),
            "exit_price_eur": round(exec_px, 6),
            "entry_reason": pos.entry_reason,
            "exit_reason": reason,
            "fees_eur": round(pos.entry_fee + fee, 4),
            "net_pnl_eur": round(net_pnl, 4),
            "net_return_pct": round(ret_pct * 100.0, 2),
        }
        trades.append(tr)
        events.append({
            "date": d_iso,
            "event": "SELL",
            "symbol": sym,
            "qty": round(pos.qty, 6),
            "price_eur": round(exec_px, 6),
            "gross_eur": round(gross, 4),
            "fee_eur": round(fee, 4),
            "reason": reason,
            "cash_after_eur": round(cash, 4),
        })

    def _buy_position(sym: str, budget_eur: float, t_idx: int, reason: str) -> bool:
        nonlocal cash, total_fees, orders_count, max_slots_observed
        if sym in positions:
            return False
        if max_slots is not None and len(positions) >= max_slots:
            return False
        s_i = sym_to_i[sym]
        open_px = float(opens_np[t_idx, s_i])
        if not math.isfinite(open_px) or open_px <= 0.0:
            return False
        spend_cap = min(budget_eur, cash)
        if spend_cap < MIN_ORDER_EUR * (1.0 + fee_rate):
            return False
        max_gross = spend_cap / (1.0 + fee_rate)
        qty = floor_qty(max_gross / open_px)
        if qty <= 0.0:
            return False
        gross = qty * open_px
        if gross < MIN_ORDER_EUR:
            return False
        fee = gross * fee_rate
        if gross + fee > cash + 1e-12:
            qty = floor_qty((cash / (1.0 + fee_rate)) / open_px)
            gross = qty * open_px
            fee = gross * fee_rate
            if qty <= 0.0 or gross < MIN_ORDER_EUR or gross + fee > cash + 1e-12:
                return False

        cash -= (gross + fee)
        if cash < 0.0 and cash > -1e-9:
            cash = 0.0
        total_fees += fee
        orders_count += 1

        atr_prev = float(atr14_np[t_idx - 1, s_i]) if t_idx > 0 else float("nan")
        stop_px, stop_kind = _initial_stop_for(strategy, open_px, atr_prev)
        d_iso = dates[t_idx].date().isoformat()
        positions[sym] = Position(
            symbol=sym,
            qty=qty,
            entry_idx=t_idx,
            entry_date=d_iso,
            entry_price=open_px,
            entry_gross=gross,
            entry_fee=fee,
            entry_reason=reason,
            peak_close=open_px,
            stop_price=stop_px,
            stop_kind=stop_kind,
        )
        if len(positions) > max_slots_observed:
            max_slots_observed = len(positions)
        events.append({
            "date": d_iso,
            "event": "BUY",
            "symbol": sym,
            "qty": round(qty, 6),
            "price_eur": round(open_px, 6),
            "gross_eur": round(gross, 4),
            "fee_eur": round(fee, 4),
            "reason": reason,
            "cash_after_eur": round(cash, 4),
        })
        return True

    def _rebalance_to_weights(target_w: dict[str, float], t_idx: int, reason: str, is_benchmark: bool = False) -> None:
        """Reequilibre a Open[t_idx] vers des poids cibles (T+0 spot, ventes d'abord puis achats)."""
        nonlocal cash, total_fees, orders_count
        if not is_benchmark and max_slots is not None:
            pos_items = [(s, w) for s, w in target_w.items() if w > 1e-9]
            if len(pos_items) > max_slots:
                pos_items.sort(key=lambda x: (-x[1], x[0]))
                target_w = dict(pos_items[:max_slots])
        # Valeur de portefeuille a Open[t_idx]
        open_prices = {s: float(opens_np[t_idx, sym_to_i[s]]) for s in symbols}
        eq_open = cash + sum(p.qty * open_prices[s] for s, p in positions.items())
        if eq_open <= 1e-9:
            return

        # 1. Ventes completes des actifs non retenus
        for sym in list(positions.keys()):
            if target_w.get(sym, 0.0) <= 1e-9:
                _sell_position(sym, open_prices[sym], t_idx, reason)

        # 2. Allegements partiels (uniquement si benchmark EW ou derive > 15% sur actif conserve)
        for sym, pos in list(positions.items()):
            tw = target_w.get(sym, 0.0)
            if tw <= 1e-9:
                continue
            cur_val = pos.qty * open_prices[sym]
            tgt_val = tw * eq_open
            diff = cur_val - tgt_val
            if (is_benchmark and diff >= MIN_ORDER_EUR) or (not is_benchmark and diff >= max(MIN_ORDER_EUR, 0.15 * eq_open)):
                q_sell = min(pos.qty, floor_qty(diff / open_prices[sym]))
                if q_sell > 0.0 and q_sell * open_prices[sym] >= MIN_ORDER_EUR:
                    gross = q_sell * open_prices[sym]
                    fee = gross * fee_rate
                    cash += gross - fee
                    total_fees += fee
                    orders_count += 1
                    frac_kept = (pos.qty - q_sell) / pos.qty
                    pos.qty -= q_sell
                    pos.entry_gross *= frac_kept
                    pos.entry_fee *= frac_kept
                    events.append({
                        "date": dates[t_idx].date().isoformat(),
                        "event": "TRIM",
                        "symbol": sym,
                        "qty": round(q_sell, 6),
                        "price_eur": round(open_prices[sym], 6),
                        "gross_eur": round(gross, 4),
                        "fee_eur": round(fee, 4),
                        "reason": reason,
                        "cash_after_eur": round(cash, 4),
                    })

        # 3. Achats / renforcements sur les cibles
        desired_buys: list[tuple[str, float, bool]] = []
        for sym, tw in target_w.items():
            if tw <= 1e-9:
                continue
            cur_val = positions[sym].qty * open_prices[sym] if sym in positions else 0.0
            need = tw * eq_open - cur_val
            if sym not in positions:
                if need >= MIN_ORDER_EUR:
                    desired_buys.append((sym, need, True))
            else:
                if (is_benchmark and need >= MIN_ORDER_EUR) or (not is_benchmark and need >= max(MIN_ORDER_EUR, 0.15 * eq_open)):
                    desired_buys.append((sym, need, False))

        total_need = sum(x[1] for x in desired_buys)
        if total_need > 0.0 and cash >= MIN_ORDER_EUR * (1.0 + fee_rate):
            scale = min(1.0, cash / (total_need * (1.0 + fee_rate)))
            for sym, need, is_new in sorted(desired_buys, key=lambda x: -x[1]):
                budget = min(cash, need * scale * (1.0 + fee_rate))
                if is_new:
                    _buy_position(sym, budget, t_idx, reason)
                else:
                    # Top-up d'une position existante
                    px = open_prices[sym]
                    if math.isfinite(px) and px > 0.0 and budget >= MIN_ORDER_EUR * (1.0 + fee_rate):
                        qty_add = floor_qty((budget / (1.0 + fee_rate)) / px)
                        gross = qty_add * px
                        fee = gross * fee_rate
                        if qty_add > 0.0 and gross >= MIN_ORDER_EUR and gross + fee <= cash + 1e-12:
                            cash -= gross + fee
                            total_fees += fee
                            orders_count += 1
                            pos = positions[sym]
                            new_qty = pos.qty + qty_add
                            pos.entry_price = (pos.entry_gross + gross) / new_qty
                            pos.qty = new_qty
                            pos.entry_gross += gross
                            pos.entry_fee += fee
                            events.append({
                                "date": dates[t_idx].date().isoformat(),
                                "event": "ADD",
                                "symbol": sym,
                                "qty": round(qty_add, 6),
                                "price_eur": round(px, 6),
                                "gross_eur": round(gross, 4),
                                "fee_eur": round(fee, 4),
                                "reason": reason,
                                "cash_after_eur": round(cash, 4),
                            })

    # Initialisation des benchmarks a l'ouverture du premier jour
    if strategy == "BTC_BH":
        scheduled_rebal[first_eval] = ({"BTC-EUR": 1.0}, "INIT_BTC_BH", max(0, first_eval - 1))
    elif strategy == "EW_CRYPTO_BH":
        ref_0 = max(0, first_eval - 1)
        elig_0 = [symbols[i] for i in range(len(symbols)) if elig_np[ref_0, i]]
        if elig_0:
            w = 1.0 / len(elig_0)
            scheduled_rebal[first_eval] = ({s: w for s in elig_0}, "INIT_EW_CRYPTO", ref_0)

    for pos_i, t in enumerate(eval_indices):
        d_cur = dates[t].date()
        d_iso = d_cur.isoformat()
        eval_dates_iso.append(d_iso)

        exited_today: set[str] = set()

        # ETAPE 1 : Sorties programmees par signal a Open[t]
        if t in scheduled_exits:
            for sym, reason in scheduled_exits.pop(t):
                if sym in positions:
                    open_px = float(opens_np[t, sym_to_i[sym]])
                    if math.isfinite(open_px) and open_px > 0.0:
                        _sell_position(sym, open_px, t, reason)
                        exited_today.add(sym)

        # ETAPE 2 : Reequilibrages programmes a Open[t] (Weekly / ML / Benchmarks)
        if t in scheduled_rebal:
            tgt_w, reason, _ = scheduled_rebal.pop(t)
            _rebalance_to_weights(
                tgt_w,
                t,
                reason,
                is_benchmark=(strategy in BENCHMARKS),
            )

        # ETAPE 3 : Entrees programmees a Open[t] (Donchian / EMA / RSI / ML)
        if t in scheduled_entries:
            entries = scheduled_entries.pop(t)
            for sym, budget_eur, reason, _ in entries:
                if max_slots is not None and len(positions) >= max_slots:
                    break
                if sym in exited_today or sym in positions:
                    continue
                _buy_position(sym, budget_eur, t, reason)

        # ETAPE 4 : Verification intrajournaliere des stops (avec stop fige <= t-1 ou initial a Open[t])
        if strategy in ACTIVE_STRATEGIES:
            for sym in list(positions.keys()):
                pos = positions[sym]
                if pos.stop_price is None or pos.stop_price <= 0.0:
                    continue
                s_i = sym_to_i[sym]
                open_px = float(opens_np[t, s_i])
                low_px = float(lows_np[t, s_i])
                if not (math.isfinite(low_px) and low_px > 0.0):
                    continue
                if low_px <= pos.stop_price:
                    if stop_at_low:
                        fill_px = low_px
                        reason = f"STOP_LOW_{pos.stop_kind}"
                    elif open_px < pos.stop_price:
                        fill_px = open_px
                        reason = f"GAP_STOP_{pos.stop_kind}"
                    else:
                        fill_px = pos.stop_price
                        reason = f"STOP_{pos.stop_kind}"
                    _sell_position(sym, fill_px, t, reason)
                    exited_today.add(sym)

        # ETAPE 5 : Valorisation Close[t] + mise a jour trailing stops pour t+1
        pos_val_close = 0.0
        for sym, pos in positions.items():
            s_i = sym_to_i[sym]
            c_px = float(closes_np[t, s_i])
            pos_val_close += pos.qty * c_px
            if strategy in ACTIVE_STRATEGIES:
                atr_t = float(atr14_np[t, s_i])
                _update_trailing_stop_at_close(strategy, pos, c_px, atr_t)

        nav_t = cash + pos_val_close
        nav_arr[pos_i] = nav_t
        exposure_arr[pos_i] = (pos_val_close / nav_t) if nav_t > 1e-9 else 0.0

        # ETAPE 6 : Generation des signaux strictement a Close[t] pour execution a t + delay
        exec_idx = t + delay
        if exec_idx > last_eval or strategy in ("CASH_EUR", "BTC_BH"):
            continue

        if strategy == "EW_CRYPTO_BH":
            # Reequilibrage trimestriel le dernier jour avant 1er jan/avr/jul/oct
            next_d = dates[t + 1].date()
            if next_d.month in (1, 4, 7, 10) and next_d.day == 1:
                elig_now = [symbols[i] for i in range(len(symbols)) if elig_np[t, i]]
                if elig_now:
                    w = 1.0 / len(elig_now)
                    scheduled_rebal[exec_idx] = ({s: w for s in elig_now}, "QUARTERLY_EW_REBAL", t)
            continue

        if strategy == "DONCHIAN_DAILY":
            strat_cap = 3
            pending_ex = _pending_exit_symbols(t, exec_idx)
            for sym in list(positions.keys()):
                if sym in pending_ex:
                    continue
                s_i = sym_to_i[sym]
                c_px = float(closes_np[t, s_i])
                l10 = float(low10_np[t, s_i])
                if math.isfinite(l10) and c_px < l10:
                    scheduled_exits.setdefault(exec_idx, []).append((sym, "DONCHIAN_LOW10_EXIT"))

            projected_held = _projected_held_at(t, exec_idx)
            free_slots = strat_cap - len(projected_held)
            if free_slots > 0:
                cands = []
                for s_i, sym in enumerate(symbols):
                    if sym in projected_held or sym in positions or not elig_np[t, s_i]:
                        continue
                    c_px = float(closes_np[t, s_i])
                    h20 = float(high20_np[t, s_i])
                    s50 = float(sma50_np[t, s_i])
                    if math.isfinite(h20) and math.isfinite(s50) and c_px > h20 and c_px > s50:
                        strength = c_px / h20 - 1.0
                        cands.append((strength, sym))
                cands.sort(key=lambda x: (-x[0], x[1]))
                slot_budget = nav_t / strat_cap
                for _, sym in cands[:free_slots]:
                    scheduled_entries.setdefault(exec_idx, []).append((sym, slot_budget, "DONCHIAN_HIGH20_BREAKOUT", t))

        elif strategy == "EMA_TREND_DAILY":
            strat_cap = 2
            slot_budget = nav_t / strat_cap
            pending_ex = _pending_exit_symbols(t, exec_idx)
            projected_held = _projected_held_at(t, exec_idx)
            for sym in ("BTC-EUR", "ETH-EUR"):
                s_i = sym_to_i[sym]
                if not elig_np[t, s_i]:
                    continue
                c_px = float(closes_np[t, s_i])
                e20 = float(ema20_np[t, s_i])
                e50 = float(ema50_np[t, s_i])
                if not (math.isfinite(e20) and math.isfinite(e50)):
                    continue
                if sym in positions:
                    if e20 < e50 and sym not in pending_ex:
                        scheduled_exits.setdefault(exec_idx, []).append((sym, "EMA20_BELOW_EMA50"))
                elif sym not in projected_held:
                    if e20 > e50 and c_px > e50:
                        scheduled_entries.setdefault(exec_idx, []).append((sym, slot_budget, "EMA20_ABOVE_EMA50", t))

        elif strategy == "WEEKLY_MOMENTUM_TOP2":
            # Rotation hebdomadaire : decision Dimanche Close[t] -> execution Lundi 00:00 UTC Open[t+1]
            if d_cur.weekday() == 6:
                passing = []
                for s_i, sym in enumerate(symbols):
                    if not elig_np[t, s_i]:
                        continue
                    c_px = float(closes_np[t, s_i])
                    r30 = float(ret30_np[t, s_i])
                    s50 = float(sma50_np[t, s_i])
                    sc = float(mom30_np[t, s_i])
                    if math.isfinite(r30) and math.isfinite(s50) and math.isfinite(sc) and r30 > 0.0 and c_px > s50:
                        passing.append((sc, sym))
                passing.sort(key=lambda x: (-x[0], x[1]))
                ranked_syms = [sym for _, sym in passing]

                # Hysteresie 1 rang (keep-buffer : un actif deja detenu dans le Top 3 est conserve)
                selected: list[str] = []
                top3 = set(ranked_syms[:3])
                for sym in ranked_syms:
                    if sym in positions and sym in top3 and len(selected) < 2:
                        selected.append(sym)
                for sym in ranked_syms:
                    if sym not in selected and len(selected) < 2:
                        selected.append(sym)

                tgt_w = {sym: 0.50 for sym in selected}
                scheduled_rebal[exec_idx] = (tgt_w, "WEEKLY_MOM_ROTATION", t)

        elif strategy == "RSI_PULLBACK_DAILY":
            strat_cap = 2
            pending_ex = _pending_exit_symbols(t, exec_idx)
            for sym, pos in list(positions.items()):
                if sym in pending_ex:
                    continue
                s_i = sym_to_i[sym]
                r7 = float(rsi7_np[t, s_i])
                days_held = t - pos.entry_idx
                if math.isfinite(r7) and r7 > 65.0:
                    scheduled_exits.setdefault(exec_idx, []).append((sym, "RSI7_ABOVE_65"))
                elif days_held >= 13:
                    # Sortie a Open[t+1] = 14 jours de detention max
                    scheduled_exits.setdefault(exec_idx, []).append((sym, "TIME_STOP_14D"))

            projected_held = _projected_held_at(t, exec_idx)
            free_slots = strat_cap - len(projected_held)
            if free_slots > 0:
                cands = []
                for s_i, sym in enumerate(symbols):
                    if sym in projected_held or sym in positions or not elig_np[t, s_i]:
                        continue
                    c_px = float(closes_np[t, s_i])
                    s100 = float(sma100_np[t, s_i])
                    r7 = float(rsi7_np[t, s_i])
                    if math.isfinite(s100) and math.isfinite(r7) and c_px > s100 and r7 < 30.0:
                        cands.append((r7, sym))
                cands.sort(key=lambda x: (x[0], x[1]))
                slot_budget = nav_t / strat_cap
                for _, sym in cands[:free_slots]:
                    scheduled_entries.setdefault(exec_idx, []).append((sym, slot_budget, "RSI7_PULLBACK_LT30", t))

        elif strategy == "ML_CRYPTO_SWING_WF":
            assert ml_probs_np is not None
            strat_cap = 2
            # Sortie quotidienne si probabilite degradee (< 0,45)
            pending_ex = _pending_exit_symbols(t, exec_idx)
            for sym in list(positions.keys()):
                if sym in pending_ex:
                    continue
                s_i = sym_to_i[sym]
                p_up = float(ml_probs_np[t, s_i])
                if math.isfinite(p_up) and p_up < mlc.PROB_EXIT_THRESHOLD:
                    scheduled_exits.setdefault(exec_idx, []).append((sym, "ML_PROB_LT_045"))

            # Reequilibrage hebdomadaire (dimanche) vers Top-2 avec p_up > 0,55
            if d_cur.weekday() == 6:
                cands = []
                for s_i, sym in enumerate(symbols):
                    if not elig_np[t, s_i]:
                        continue
                    p_up = float(ml_probs_np[t, s_i])
                    if math.isfinite(p_up) and p_up > mlc.PROB_ENTRY_THRESHOLD:
                        cands.append((p_up, sym))
                cands.sort(key=lambda x: (-x[0], x[1]))
                selected = [sym for _, sym in cands[:strat_cap]]
                tgt_w = {sym: 0.50 for sym in selected}
                scheduled_rebal[exec_idx] = (tgt_w, "ML_WEEKLY_TOP2", t)
            else:
                # Si un slot s'est libere en semaine, autoriser entree sur signal fort p_up > 0,55
                projected_held = _projected_held_at(t, exec_idx)
                free_slots = strat_cap - len(projected_held)
                if free_slots > 0:
                    cands = []
                    for s_i, sym in enumerate(symbols):
                        if sym in projected_held or sym in positions or not elig_np[t, s_i]:
                            continue
                        p_up = float(ml_probs_np[t, s_i])
                        if math.isfinite(p_up) and p_up > mlc.PROB_ENTRY_THRESHOLD:
                            cands.append((p_up, sym))
                    cands.sort(key=lambda x: (-x[0], x[1]))
                    slot_budget = nav_t / float(strat_cap)
                    for _, sym in cands[:free_slots]:
                        scheduled_entries.setdefault(exec_idx, []).append((sym, slot_budget, "ML_DAILY_ENTRY_GT055", t))

    # Positions ouvertes en fin de fenetre
    open_positions = []
    for sym, pos in sorted(positions.items()):
        s_i = sym_to_i[sym]
        last_c = float(closes_np[last_eval, s_i])
        val = pos.qty * last_c
        unrl = val - (pos.entry_gross + pos.entry_fee)
        open_positions.append({
            "symbol": sym,
            "name": col.CRYPTO_META[sym]["name"],
            "qty": round(pos.qty, 6),
            "entry_date": pos.entry_date,
            "entry_price_eur": round(pos.entry_price, 6),
            "last_close_eur": round(last_c, 6),
            "value_eur": round(val, 2),
            "unrealized_pnl_eur": round(unrl, 2),
            "unrealized_pct": round((unrl / max(pos.entry_gross + pos.entry_fee, 1e-9)) * 100.0, 2),
            "stop_price_eur": round(pos.stop_price, 6) if pos.stop_price is not None else None,
            "stop_kind": pos.stop_kind,
            "stop_dist_pct": round(((pos.stop_price / last_c) - 1.0) * 100.0, 2) if (pos.stop_price and last_c > 0) else None,
        })

    trade_stats = _compute_trade_stats(trades)
    return {
        "strategy": strategy,
        "fee_profile": fee_profile,
        "initial_capital": float(initial_capital),
        "start_date": eval_dates_iso[0],
        "end_date": eval_dates_iso[-1],
        "n_days": len(eval_dates_iso),
        "dates": eval_dates_iso,
        "nav": nav_arr,
        "final_equity": round(float(nav_arr[-1]), 2),
        "cash_end": round(float(cash), 2),
        "total_fees_eur": round(float(total_fees), 4),
        "orders": int(orders_count),
        "max_concurrent_positions": int(max_slots_observed),
        "avg_exposure": round(float(np.mean(exposure_arr)), 4),
        "open_positions": open_positions,
        "trades": trades,
        "events": events,
        "trade_stats": trade_stats,
    }
