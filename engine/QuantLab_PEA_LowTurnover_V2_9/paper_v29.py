"""QuantLab V2.9 - Moteur Paper Trading PEA Low-Turnover (Double Suivi) & Ticket BoursoBank.

SECURITE ABSOLUE :
- ZERO ordre reel, ZERO cle API BoursoBank, ZERO scraping, ZERO connexion courtier.
- Double suivi simultane sur comptes virtuels 1 000 EUR et 10 000 EUR (4 comptes virtuels) :
    * CW8_VOL_OVERLAY (Moreira-Muir cible 18 % vol, bande morte 15 %, poche defensive €STR XEON proxy)
    * ML_REGIME_WF    (Logistique L2=25 purgee 21j, bande morte 20 %, poche defensive €STR XEON proxy)
- Contraintes reelles BoursoBank : parts entieres, min 100 EUR, 0 EUR FX, 0 % impot interne PEA,
  reglement Euronext T+2, bareme BoursoMarkets (0 % achat, 0,50 % vente + 0,05 % spread).
- Controle horloge NTP strict via QuantLab_Cloture_V2_2/horloge.py (lecture seule) :
  en --mode live, toute derive > 30 s ou sonde indisponible impose ABSTENTION_HORLOGE.
- Journal append-only chaine SHA-256 : PRIVE/paper_v29_ledger.jsonl
- Etat complet : paper_v29_state.json
- Ticket lisible : alerts/dernier_ticket_bourso_v29.md (+ notification optionnelle via notify_v28.py).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent
PRIVE = ROOT / "PRIVE"
ALERTS_DIR = ROOT / "alerts"
V22_DIR = WORK / "QuantLab_Cloture_V2_2"
V28_DIR = WORK / "QuantLab_PEA_Bourso_V2_8"

for p in (str(ROOT), str(V22_DIR), str(V28_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import collecte_v29 as col
import horloge as h22
import ml_regime_v29 as mlr
import notify_v28 as not28
import pea_v29_engine as eng

PARIS_TZ = ZoneInfo("Europe/Paris")
UTC = timezone.utc
GENESIS_HASH = "0" * 64

LEDGER_PATH = PRIVE / "paper_v29_ledger.jsonl"
STATE_PATH = ROOT / "paper_v29_state.json"
TICKET_PATH = ALERTS_DIR / "dernier_ticket_bourso_v29.md"

TRACKED_STRATEGIES = ["CW8_VOL_OVERLAY", "ML_REGIME_WF"]
PRIMARY_STRATEGY = "CW8_VOL_OVERLAY"
ACCOUNTS_EUR = [1000.0, 10000.0]
CASH_MODE = "cash_estr"


def euronext_close_paris(day: date) -> datetime | None:
    if not eng.is_euronext_trading_day(day):
        return None
    close_t = time(14, 5) if (day.month, day.day) in ((12, 24), (12, 31)) else time(17, 30)
    return datetime.combine(day, close_t, tzinfo=PARIS_TZ)


def euronext_finalization_time_paris(day: date) -> datetime | None:
    cl = euronext_close_paris(day)
    return cl + timedelta(minutes=30) if cl is not None else None


def _canonical_json(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")


def verify_chain(journal_path: Path = LEDGER_PATH) -> tuple[bool, int, str]:
    if not journal_path.exists():
        return True, 0, GENESIS_HASH
    prev_hash = GENESIS_HASH
    count = 0
    for idx, ln in enumerate(journal_path.read_text(encoding="utf-8").splitlines()):
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("seq") != idx or rec.get("prev_sha256") != prev_hash:
            return False, count, prev_hash
        body = {k: v for k, v in rec.items() if k != "sha256"}
        recalc = hashlib.sha256(_canonical_json(body)).hexdigest()
        if rec.get("sha256") != recalc:
            return False, count, prev_hash
        prev_hash = rec["sha256"]
        count += 1
    return True, count, prev_hash


def append_chained_entry(journal_path: Path, payload: dict) -> dict:
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    ok, count, prev_hash = verify_chain(journal_path)
    if not ok:
        raise ValueError(f"Rupture de chaine SHA-256 dans {journal_path}")
    entry = {"seq": count, "prev_sha256": prev_hash, **payload}
    entry["sha256"] = hashlib.sha256(_canonical_json(entry)).hexdigest()
    with journal_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    return entry


def check_live_clock() -> dict:
    """Controle d'horloge strict via QuantLab_Cloture_V2_2/horloge.py (lecture seule)."""
    try:
        clk = h22.measure()
    except Exception as exc:
        return {
            "valid": False,
            "decision": "ABSTENTION_HORLOGE",
            "reason": f"Sonde horloge indisponible ({type(exc).__name__})",
            "drift_seconds": None,
            "probes": [],
            "utc_checked": datetime.now(UTC).isoformat(),
        }
    valide = bool(clk.get("valid", False))
    probes = clk.get("probes", [])
    skews = [abs(float(p["skew"])) for p in probes if "skew" in p and p["skew"] is not None]
    max_skew = round(max(skews), 2) if skews else None
    if not valide:
        return {
            "valid": False,
            "decision": "ABSTENTION_HORLOGE",
            "reason": f"Derive horloge locale detectee (ecart max={max_skew} s > 30 s ou sonde BCE/Fed hors ligne) — ordre live bloque par securite.",
            "drift_seconds": max_skew,
            "probes": probes,
            "utc_checked": datetime.now(UTC).isoformat(),
        }
    return {
        "valid": True,
        "decision": "HORLOGE_CONFORME",
        "reason": f"Horloge NTP conforme (ecart max={max_skew} s <= 30 s, sondes BCE et Fed concordantes).",
        "drift_seconds": max_skew,
        "probes": probes,
        "utc_checked": datetime.now(UTC).isoformat(),
    }


def compute_latest_signals_v29(dataset: dict) -> dict:
    dates = dataset["dates"]
    latest_idx = len(dates) - 1
    latest_d = dates[latest_idx].date()
    latest_iso = latest_d.isoformat()

    signals = eng.precompute_signals_v29(dataset, decision_indices_override=[latest_idx])
    feats = signals["feats"]

    v20 = float(feats["vol20"][latest_idx])
    v60 = float(feats["vol60"][latest_idx])
    v_blend = max(0.5 * v60 + 0.5 * v20, 0.05) if (np.isfinite(v20) and np.isfinite(v60)) else 0.18
    w_vol = float(np.clip(eng.VOL_OVERLAY_TARGET / v_blend, eng.VOL_OVERLAY_FLOOR, 1.0))

    p_stress = float(signals["ml_probs"][latest_idx])
    w_ml = mlr.stress_prob_to_cw8_weight(p_stress)

    cw8_px = float(dataset["close"][col.PEA_BENCH].iloc[latest_idx])
    sma200 = float(feats["sma200"][latest_idx])
    xeon_px = float(dataset["close"][col.ESTR_PROXY].iloc[latest_idx])

    is_me = bool(eng.is_euronext_month_end(latest_d))
    next_rebal_d = eng.next_euronext_month_end(latest_d)

    targets = {
        "CW8_VOL_OVERLAY": {
            col.PEA_BENCH: round(w_vol, 4),
            **(
                {col.ESTR_PROXY: round(1.0 - w_vol, 4)}
                if (1.0 - w_vol) > 1e-4
                else {}
            ),
        },
        "ML_REGIME_WF": {
            col.PEA_BENCH: round(w_ml, 4),
            **(
                {col.ESTR_PROXY: round(1.0 - w_ml, 4)}
                if (1.0 - w_ml) > 1e-4
                else {}
            ),
        },
    }

    return {
        "as_of_euronext_date": latest_iso,
        "is_month_end_rebalance_day": is_me,
        "next_rebalance_date": next_rebal_d.isoformat(),
        "next_euronext_exec_date": eng.add_euronext_trading_days(latest_d, 1).isoformat(),
        "next_settlement_t2_date": eng.add_euronext_trading_days(latest_d, 3).isoformat(),
        "cw8_close_eur": round(cw8_px, 2),
        "cw8_sma200_eur": round(sma200, 2) if np.isfinite(sma200) else None,
        "cw8_vol20": round(v20, 4) if np.isfinite(v20) else None,
        "cw8_vol60": round(v60, 4) if np.isfinite(v60) else None,
        "cw8_vol_blend": round(v_blend, 4),
        "xeon_net_ter_close_eur": round(xeon_px, 2),
        "vix_lag1": round(float(dataset["macro"]["vix_lag1"].iloc[latest_idx]), 2),
        "yc_slope_lag1": round(float(dataset["macro"]["yc_slope_lag1"].iloc[latest_idx]), 3),
        "ml_p_stress": round(p_stress, 4),
        "ml_raw_cw8_weight": round(w_ml, 4),
        "vol_overlay_raw_cw8_weight": round(w_vol, 4),
        "targets": targets,
        "signals_obj": signals,
    }


def _compute_orders_with_deadband(
    shares: dict[str, int],
    cash_avail: float,
    pending_t2: list[list],
    last_closes: dict[str, float],
    target_w: dict[str, float],
    deadband: float,
    next_open_d: date,
    is_rebal_due: bool,
) -> dict:
    profile = eng.FEE_PROFILES["bourso_markets"]
    buy_rate = profile["buy_comm"] + profile["buy_spread"]
    sell_rate = profile["sell_comm"] + profile["sell_spread"]

    maturing = sum(float(amt) for s_iso, amt in pending_t2 if date.fromisoformat(s_iso) <= next_open_d)
    locked = sum(float(amt) for s_iso, amt in pending_t2 if date.fromisoformat(s_iso) > next_open_d)
    liquid_cash = float(cash_avail) + maturing

    pos_val = sum(int(q) * float(last_closes[s]) for s, q in shares.items() if int(q) > 0)
    equity_ref = liquid_cash + locked + pos_val
    cur_cw8_w = (shares.get(col.PEA_BENCH, 0) * last_closes[col.PEA_BENCH]) / equity_ref if equity_ref > 1e-9 else 0.0
    tgt_cw8_w = float(target_w.get(col.PEA_BENCH, 0.0))

    if not is_rebal_due:
        return {
            "order_status": "HORS_FIN_DE_MOIS",
            "deadband_triggered": False,
            "current_cw8_weight": round(cur_cw8_w, 4),
            "target_cw8_weight": round(tgt_cw8_w, 4),
            "suggested_orders_next_open": [],
            "suggested_orders_t2": [],
        }

    if abs(tgt_cw8_w - cur_cw8_w) < deadband and pos_val > 0:
        return {
            "order_status": f"BANDE_MORTE_ACTIVE (|Δw|={abs(tgt_cw8_w - cur_cw8_w)*100:.1f}% < {deadband*100:.0f}%)",
            "deadband_triggered": True,
            "current_cw8_weight": round(cur_cw8_w, 4),
            "target_cw8_weight": round(tgt_cw8_w, 4),
            "suggested_orders_next_open": [],
            "suggested_orders_t2": [],
        }

    orders_j0 = []
    orders_t2 = []
    sell_proceeds = 0.0
    t2_d = eng.add_euronext_trading_days(next_open_d, eng.SETTLEMENT_DAYS)
    desired_buys = []

    for sym in sorted(set(shares.keys()) | set(target_w.keys())):
        cur_q = int(shares.get(sym, 0))
        px = float(last_closes[sym])
        tw = float(target_w.get(sym, 0.0))
        delta = tw * equity_ref - cur_q * px
        if tw <= 1e-9 and cur_q > 0:
            gross = cur_q * px
            sell_proceeds += gross * (1.0 - sell_rate)
            orders_j0.append({
                "action": "VENDRE (SORTIE)",
                "symbol": sym,
                "qty": cur_q,
                "est_price_eur": round(px, 2),
                "est_amount_eur": round(gross, 2),
                "settlement_date": t2_d.isoformat(),
            })
        elif delta <= -eng.MIN_ORDER_EUR and cur_q > 0:
            q_s = min(cur_q, int(math.floor(abs(delta) / px)))
            if q_s > 0 and q_s * px >= eng.MIN_ORDER_EUR:
                gross = q_s * px
                sell_proceeds += gross * (1.0 - sell_rate)
                orders_j0.append({
                    "action": "ALLÉGER",
                    "symbol": sym,
                    "qty": q_s,
                    "est_price_eur": round(px, 2),
                    "est_amount_eur": round(gross, 2),
                    "settlement_date": t2_d.isoformat(),
                })
        elif delta >= eng.MIN_ORDER_EUR:
            desired_buys.append((sym, delta, tw))

    rem_cash = liquid_cash
    rem_buys = []
    for sym, req, tw in sorted(desired_buys, key=lambda x: -x[1]):
        px = float(last_closes[sym])
        if rem_cash >= eng.MIN_ORDER_EUR * (1.0 + buy_rate):
            budget = min(req, rem_cash * eng.BUY_GAP_CUSHION)
            q_b = min(int(math.floor(budget / (px * (1.0 + buy_rate)))), int(math.floor(rem_cash / (px * (1.0 + buy_rate)))))
            if q_b > 0 and q_b * px >= eng.MIN_ORDER_EUR:
                gross = q_b * px
                rem_cash -= gross * (1.0 + buy_rate)
                orders_j0.append({
                    "action": "ACHETER",
                    "symbol": sym,
                    "qty": q_b,
                    "est_price_eur": round(px, 2),
                    "est_amount_eur": round(gross, 2),
                })
                if req - gross >= eng.MIN_ORDER_EUR:
                    rem_buys.append((sym, req - gross, tw))
                continue
        rem_buys.append((sym, req, tw))

    t2_cash = rem_cash + sell_proceeds + locked
    if rem_buys and sell_proceeds + locked > 0:
        for sym, req, tw in sorted(rem_buys, key=lambda x: -x[1]):
            px = float(last_closes[sym])
            if t2_cash >= eng.MIN_ORDER_EUR * (1.0 + buy_rate):
                budget = min(req, t2_cash * eng.BUY_GAP_CUSHION)
                q_b = int(math.floor(budget / (px * (1.0 + buy_rate))))
                if q_b > 0 and q_b * px >= eng.MIN_ORDER_EUR:
                    gross = q_b * px
                    t2_cash -= gross * (1.0 + buy_rate)
                    orders_t2.append({
                        "action": "ACHETER (APRÈS T+2)",
                        "symbol": sym,
                        "qty": q_b,
                        "est_price_eur": round(px, 2),
                        "est_amount_eur": round(gross, 2),
                        "earliest_exec_date": t2_d.isoformat(),
                    })

    return {
        "order_status": "REEQUILIBRAGE_FIN_DE_MOIS",
        "deadband_triggered": False,
        "current_cw8_weight": round(cur_cw8_w, 4),
        "target_cw8_weight": round(tgt_cw8_w, 4),
        "suggested_orders_next_open": orders_j0,
        "suggested_orders_t2": orders_t2,
    }


def _read_ledger_watermarks(ledger_path: Path) -> dict:
    """Lit les derniers marqueurs temporels et evenements deja persistes par compte."""
    account_last_date: dict[str, str] = {}
    account_events: dict[str, list[dict]] = {}
    system_last_date: str | None = None
    if not ledger_path.exists():
        return {
            "account_last_date": account_last_date,
            "account_events": account_events,
            "system_last_date": system_last_date,
        }
    for ln in ledger_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        acct = str(rec.get("account", ""))
        d_iso = str(rec.get("date", ""))
        if not d_iso:
            continue
        if acct == "SYSTEM_CLOCK_GATE" or rec.get("event") == "CLOCK_CHECK":
            if system_last_date is None or d_iso > system_last_date:
                system_last_date = d_iso
        else:
            prev_d = account_last_date.get(acct)
            if prev_d is None or d_iso > prev_d:
                account_last_date[acct] = d_iso
            account_events.setdefault(acct, []).append(rec)
    return {
        "account_last_date": account_last_date,
        "account_events": account_events,
        "system_last_date": system_last_date,
    }


def _replay_account_2026(
    dataset: dict,
    signals: dict,
    strategy: str,
    initial_capital: float,
    ledger_path: Path,
    mode_tag: str,
    append_after_date: str | None = None,
    existing_events: list[dict] | None = None,
) -> dict:
    """Rejoue 2026 jour par jour avec journalisation SHA-256 incrementale pour un compte virtuel V2.9."""
    acct_id = f"{strategy}_{int(initial_capital)}EUR"
    profile = eng.FEE_PROFILES["bourso_markets"]
    buy_rate = profile["buy_comm"] + profile["buy_spread"]
    sell_rate = profile["sell_comm"] + profile["sell_spread"]
    deadband = eng.VOL_OVERLAY_DEADBAND if strategy == "CW8_VOL_OVERLAY" else eng.ML_DEADBAND

    dates = dataset["dates"]
    opens = dataset["open"]
    closes = dataset["close"]
    dividends = dataset["dividends"]
    feats = signals["feats"]
    month_ends = signals["month_ends"]
    ml_probs = signals["ml_probs"]

    eval_indices = np.where(dates >= pd.Timestamp("2026-01-02"))[0]
    first_eval = int(eval_indices[0])
    last_eval = int(eval_indices[-1])
    init_dec = first_eval - 1

    cash_avail = float(initial_capital)
    shares: dict[str, int] = {}
    pending_t2: list[tuple[date, float]] = []
    scheduled: list[tuple[int, int, dict[str, float], bool]] = []
    total_fees = 0.0
    total_divs = 0.0
    recent_events: list[dict] = list(existing_events) if (append_after_date is not None and existing_events is not None) else []
    events_count = len(recent_events)
    curve_dates: list[str] = []
    curve_navs: list[float] = []

    def _record_event(d_iso_ev: str, payload: dict) -> None:
        nonlocal events_count
        if append_after_date is None or d_iso_ev > append_after_date:
            ev = append_chained_entry(ledger_path, payload)
            events_count += 1
            recent_events.append(ev)

    def _target_for(dec_idx: int, is_init: bool) -> dict[str, float] | None:
        pend = sum(a for _, a in pending_t2)
        pos_v = sum(q * float(closes[s].iloc[dec_idx]) for s, q in shares.items() if q > 0)
        eq = cash_avail + pend + pos_v
        cur_cw8 = (shares.get(col.PEA_BENCH, 0) * float(closes[col.PEA_BENCH].iloc[dec_idx])) / eq if eq > 1e-9 else 0.0

        if strategy == "CW8_VOL_OVERLAY":
            v20 = float(feats["vol20"][dec_idx])
            v60 = float(feats["vol60"][dec_idx])
            vb = max(0.5 * v60 + 0.5 * v20, 0.05) if (np.isfinite(v20) and np.isfinite(v60)) else 0.18
            w_t = float(np.clip(eng.VOL_OVERLAY_TARGET / vb, eng.VOL_OVERLAY_FLOOR, 1.0))
        else:
            p_s = ml_probs.get(dec_idx)
            if p_s is None:
                m = mlr.fit_logistic_l2_purged(feats["X"], feats["y_stress"], decision_idx=dec_idx)
                p_s = mlr.predict_stress_prob(m, feats["X"][dec_idx])
            w_t = mlr.stress_prob_to_cw8_weight(p_s)

        if not is_init and abs(w_t - cur_cw8) < deadband:
            return None
        out = {col.PEA_BENCH: w_t}
        if 1.0 - w_t > 1e-6:
            out[col.ESTR_PROXY] = 1.0 - w_t
        return out

    init_tgt = _target_for(init_dec, is_init=True)
    if init_tgt is not None:
        scheduled.append((first_eval, init_dec, init_tgt, False))

    for pos, t in enumerate(eval_indices):
        d_cur = dates[t].date()
        d_iso = d_cur.isoformat()

        # 1. T+2
        still = []
        for sd, amt in pending_t2:
            if sd <= d_cur:
                cash_avail += amt
                _record_event(d_iso, {
                    "mode": mode_tag, "account": acct_id, "date": d_iso, "event": "SETTLE_T2",
                    "symbol": "EUR", "qty": 0, "price_eur": 1.0, "gross_eur": round(amt, 2),
                    "fee_eur": 0.0, "cash_after_eur": round(cash_avail, 2),
                })
            else:
                still.append((sd, amt))
        pending_t2 = still

        # 2. Dividendes
        for sym, q in list(shares.items()):
            if q > 0:
                dv = float(dividends[sym].iloc[t])
                if dv > 0:
                    dc = q * dv
                    cash_avail += dc
                    total_divs += dc
                    _record_event(d_iso, {
                        "mode": mode_tag, "account": acct_id, "date": d_iso, "event": "DIVIDEND_PEA",
                        "symbol": sym, "qty": q, "price_eur": round(dv, 4), "gross_eur": round(dc, 2),
                        "fee_eur": 0.0, "cash_after_eur": round(cash_avail, 2),
                    })

        # 3. Ordres dus a l'ouverture
        due = [o for o in scheduled if o[0] <= t]
        scheduled = [o for o in scheduled if o[0] > t]
        if due:
            _, ref_idx, tgt_w, buy_only = due[-1]
            ref_idx = min(ref_idx, t - 1)
            pend_sum = sum(a for _, a in pending_t2)
            eq_ref = cash_avail + pend_sum + sum(q * float(closes[s].iloc[ref_idx]) for s, q in shares.items() if q > 0)
            sells = []
            buys = []
            for sym in sorted(set(shares.keys()) | set(tgt_w.keys())):
                cq = shares.get(sym, 0)
                rpx = float(closes[sym].iloc[ref_idx])
                tw = float(tgt_w.get(sym, 0.0))
                delta = tw * eq_ref - cq * rpx
                if not buy_only:
                    if tw <= 1e-9 and cq > 0:
                        sells.append((sym, cq, True))
                    elif delta <= -eng.MIN_ORDER_EUR and cq > 0:
                        qs = min(cq, int(math.floor(abs(delta) / rpx)))
                        if qs > 0 and qs * rpx >= eng.MIN_ORDER_EUR:
                            sells.append((sym, qs, False))
                if delta >= eng.MIN_ORDER_EUR:
                    buys.append((sym, delta))

            did_sell = False
            for sym, qs, is_full in sells:
                px = float(opens[sym].iloc[t])
                gross = qs * px
                if not is_full and gross < eng.MIN_ORDER_EUR:
                    continue
                fee = gross * sell_rate
                net_p = gross - fee
                shares[sym] = shares.get(sym, 0) - qs
                if shares[sym] <= 0:
                    shares.pop(sym, None)
                sd = eng.add_euronext_trading_days(d_cur, eng.SETTLEMENT_DAYS)
                pending_t2.append((sd, net_p))
                total_fees += fee
                did_sell = True
                _record_event(d_iso, {
                    "mode": mode_tag, "account": acct_id, "date": d_iso, "event": "SELL",
                    "symbol": sym, "qty": qs, "price_eur": round(px, 4), "gross_eur": round(gross, 2),
                    "fee_eur": round(fee, 2), "cash_after_eur": round(cash_avail, 2), "settle_date": sd.isoformat(),
                })

            if did_sell and buys:
                settle_idx = min(last_eval, t + eng.SETTLEMENT_DAYS)
                if settle_idx > t:
                    scheduled.append((settle_idx, t, tgt_w, True))

            if buys and cash_avail >= eng.MIN_ORDER_EUR * (1.0 + buy_rate):
                total_req = sum(v for _, v in buys)
                sc = min(1.0, (cash_avail * eng.BUY_GAP_CUSHION) / total_req) if total_req > 0 else 0.0
                for sym, req in sorted(buys, key=lambda x: -x[1]):
                    budget = req * sc
                    if budget < eng.MIN_ORDER_EUR:
                        if req >= eng.MIN_ORDER_EUR and cash_avail >= eng.MIN_ORDER_EUR * (1.0 + buy_rate):
                            budget = min(req, cash_avail / (1.0 + buy_rate))
                        else:
                            continue
                    rpx = float(closes[sym].iloc[ref_idx])
                    px = float(opens[sym].iloc[t])
                    qp = int(math.floor(budget / (rpx * (1.0 + buy_rate))))
                    qm = int(math.floor(cash_avail / (px * (1.0 + buy_rate))))
                    qe = min(qp, qm)
                    if qe <= 0:
                        continue
                    gross = qe * px
                    if gross < eng.MIN_ORDER_EUR:
                        if (qe + 1) <= qm and (qe + 1) * px <= req * 1.15:
                            qe += 1
                            gross = qe * px
                        else:
                            continue
                    fee = gross * buy_rate
                    if gross + fee > cash_avail + 1e-9:
                        continue
                    cash_avail -= gross + fee
                    shares[sym] = shares.get(sym, 0) + qe
                    total_fees += fee
                    _record_event(d_iso, {
                        "mode": mode_tag, "account": acct_id, "date": d_iso, "event": "BUY",
                        "symbol": sym, "qty": qe, "price_eur": round(px, 4), "gross_eur": round(gross, 2),
                        "fee_eur": round(fee, 2), "cash_after_eur": round(cash_avail, 2),
                    })

        pend_sum = sum(a for _, a in pending_t2)
        pos_v = sum(q * float(closes[s].iloc[t]) for s, q in shares.items() if q > 0)
        nav = cash_avail + pend_sum + pos_v
        if pos % 5 == 0 or pos == len(eval_indices) - 1:
            curve_dates.append(d_iso)
            curve_navs.append(round(nav, 2))

        if t < last_eval and t in month_ends:
            nt = _target_for(t, is_init=False)
            if nt is not None:
                scheduled.append((t + 1, t, nt, False))

    latest_d = dates[last_eval].date()
    next_open_d = eng.add_euronext_trading_days(latest_d, 1)
    last_closes = {s: float(closes[s].iloc[last_eval]) for s in (col.PEA_BENCH, col.ESTR_PROXY)}
    positions = [
        {
            "symbol": s,
            "name": col.ETF_META[s]["name"],
            "qty": int(q),
            "last_close_eur": round(last_closes[s], 2),
            "value_eur": round(q * last_closes[s], 2),
        }
        for s, q in sorted(shares.items())
        if q > 0
    ]
    pend_list = [[sd.isoformat(), round(amt, 4)] for sd, amt in pending_t2]
    pend_tot = sum(amt for _, amt in pending_t2)
    pos_tot = sum(p["value_eur"] for p in positions)
    eq_final = cash_avail + pend_tot + pos_tot

    latest_tgt = {
        col.PEA_BENCH: (
            float(np.clip(eng.VOL_OVERLAY_TARGET / max(0.5 * feats["vol60"][last_eval] + 0.5 * feats["vol20"][last_eval], 0.05), eng.VOL_OVERLAY_FLOOR, 1.0))
            if strategy == "CW8_VOL_OVERLAY"
            else mlr.stress_prob_to_cw8_weight(float(signals["ml_probs"][last_eval]))
        )
    }
    if 1.0 - latest_tgt[col.PEA_BENCH] > 1e-4:
        latest_tgt[col.ESTR_PROXY] = 1.0 - latest_tgt[col.PEA_BENCH]

    order_plan = _compute_orders_with_deadband(
        shares=shares,
        cash_avail=cash_avail,
        pending_t2=pend_list,
        last_closes=last_closes,
        target_w=latest_tgt,
        deadband=deadband,
        next_open_d=next_open_d,
        is_rebal_due=bool(eng.is_euronext_month_end(latest_d)),
    )

    return {
        "account_id": acct_id,
        "strategy": strategy,
        "cash_mode": CASH_MODE,
        "deadband": deadband,
        "initial_capital_eur": initial_capital,
        "final_equity_eur": round(eq_final, 2),
        "net_return_2026": round(eq_final / initial_capital - 1.0, 6),
        "cash_available_eur": round(cash_avail, 2),
        "pending_t2_eur": round(pend_tot, 2),
        "positions_value_eur": round(pos_tot, 2),
        "total_fees_eur": round(total_fees, 2),
        "total_dividends_eur": round(total_divs, 2),
        "positions": positions,
        "events_count": events_count,
        "recent_events": recent_events[-25:],
        "order_plan": order_plan,
        "curve": {"dates": curve_dates, "nav": curve_navs},
    }


def render_ticket_v29(state: dict) -> str:
    sig = state["latest_signals"]
    clk = state["live_clock_check"]
    accts = state["accounts"]
    a_vol10 = accts["CW8_VOL_OVERLAY_10000"]
    a_ml10 = accts["ML_REGIME_WF_10000"]

    lines = [
        "# TICKET COPILOTE PEA BOURSOBANK — QUANTLAB V2.9 (LOW-TURNOVER CLOUD)",
        "",
        "> **SIMULATION FICTIVE — AUCUN ORDRE ENVOYÉ**",
        "> QuantLab V2.9 ne se connecte jamais à BoursoBank, ne détient aucune clé courtier",
        "> et n'envoie aucun ordre réel. Document purement informatif à vérifier manuellement.",
        "",
        f"- **Date de clôture Euronext analysée :** `{sig['as_of_euronext_date']}`",
        f"- **Prochaine ouverture Euronext :** `{sig['next_euronext_exec_date']}` (règlement T+2 : `{sig['next_settlement_t2_date']}`)",
        f"- **Jour de rééquilibrage fin de mois :** `{'OUI' if sig['is_month_end_rebalance_day'] else 'NON'}` (prochain : `{sig['next_rebalance_date']}`)",
        f"- **Contrôle horloge NTP (`horloge.py`) :** `{clk['decision']}` — {clk['reason']}",
        f"- **Mode de trésorerie défensive :** `cash_estr` (proxy historique `XEON.DE` = `CSH2.PA` PEA moins 0,10 %/an TER)",
        "",
        "## 1. État du marché & signaux causaux V2.9",
        f"- `CW8.PA` clôture : **{sig['cw8_close_eur']:.2f} €** (SMA200 : `{sig['cw8_sma200_eur']}` €, vol blend 20j/60j : `{sig['cw8_vol_blend']*100:.2f} %`)",
        f"- `XEON.DE` net TER (proxy `CSH2.PA`) : **{sig['xeon_net_ter_close_eur']:.2f} €**",
        f"- Macro US causale (`t−1`) : `VIX = {sig['vix_lag1']:.2f}` · Pente `TNX−IRX = {sig['yc_slope_lag1']:+.3f}`",
        f"- **`CW8_VOL_OVERLAY` (cible 18 % vol, bande morte 15 %) :** cible CW8 = `{sig['vol_overlay_raw_cw8_weight']*100:.1f} %`",
        f"- **`ML_REGIME_WF` (logistique L2=25 purgée 21j, bande morte 20 %) :** `p_stress = {sig['ml_p_stress']*100:.1f} %` ⇒ cible CW8 = `{sig['ml_raw_cw8_weight']*100:.1f} %`",
        "",
        "## 2. Double suivi virtuel 2026 (10 000 € fictifs, BoursoMarkets)",
        f"- **CW8_VOL_OVERLAY (10 k€) :** `{a_vol10['final_equity_eur']:.2f} €` (`{a_vol10['net_return_2026']*100:+.2f} %`) · Frais : `{a_vol10['total_fees_eur']:.2f} €` · Statut : `{a_vol10['order_plan']['order_status']}`",
        f"- **ML_REGIME_WF (10 k€) :** `{a_ml10['final_equity_eur']:.2f} €` (`{a_ml10['net_return_2026']*100:+.2f} %`) · Frais : `{a_ml10['total_fees_eur']:.2f} €` · Statut : `{a_ml10['order_plan']['order_status']}`",
        "",
        "## 3. Ordres manuels suggérés (compte 10 000 € `CW8_VOL_OVERLAY`)",
    ]

    if not clk["valid"] and state["mode"] == "live":
        lines.append("- **ABSTENTION_HORLOGE** : Aucun ordre live suggéré tant que la dérive d'horloge dépasse 30 s.")
    else:
        ord_j0 = a_vol10["order_plan"]["suggested_orders_next_open"]
        ord_t2 = a_vol10["order_plan"]["suggested_orders_t2"]
        if not ord_j0 and not ord_t2:
            lines.append(f"- **Aucun ordre à passer** (`{a_vol10['order_plan']['order_status']}`).")
        else:
            for o in ord_j0:
                lines.append(f"- **[J0 Ouverture]** {o['action']} `{o['symbol']}` × `{o['qty']}` (~`{o['est_amount_eur']:.2f} €` à `{o['est_price_eur']:.2f} €`)")
            for o in ord_t2:
                lines.append(f"- **[Après T+2 : {o['earliest_exec_date']}]** {o['action']} `{o['symbol']}` × `{o['qty']}` (~`{o['est_amount_eur']:.2f} €`)")

    lines.extend([
        "",
        "---",
        "*Gouvernance : `AUTO_PROMOTE_LIVE = False` · Verdict statistique global : NO-GO argent réel tant que la validation prospective post-2026-12-29 n'est pas confirmée.*",
        "",
    ])
    return "\n".join(lines)


def run_paper_v29(mode: str = "live", reset: bool = False, notify: bool = False) -> dict:
    col.verify_plan_freeze()
    dataset = col.load_aligned_dataset()
    latest_sig = compute_latest_signals_v29(dataset)
    clk = check_live_clock()

    if reset and LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    # Rejeu deterministe propre si ledger absent ou reset, sinon ajout incremental strictement idempotent
    ok_init, n_init, head_init = verify_chain(LEDGER_PATH)
    if not ok_init:
        raise ValueError("Chaine SHA-256 PRIVE/paper_v29_ledger.jsonl corrompue !")

    if n_init == 0 or mode == "replay":
        if LEDGER_PATH.exists():
            LEDGER_PATH.unlink()
        accounts = {}
        for strat in TRACKED_STRATEGIES:
            for cap in ACCOUNTS_EUR:
                key = f"{strat}_{int(cap)}"
                accounts[key] = _replay_account_2026(
                    dataset, latest_sig["signals_obj"], strat, cap, LEDGER_PATH, f"{mode}_2026"
                )
    else:
        wm = _read_ledger_watermarks(LEDGER_PATH)
        prev = None
        prev_as_of = None
        if STATE_PATH.exists():
            try:
                prev_cand = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                if prev_cand.get("ledger_chain", {}).get("head_sha256") == head_init:
                    prev = prev_cand
                    prev_as_of = prev.get("latest_signals", {}).get("as_of_euronext_date")
            except Exception:
                prev = None

        if prev is not None and prev_as_of == latest_sig["as_of_euronext_date"] and prev.get("accounts"):
            accounts = prev["accounts"]
        else:
            accounts = {}
            for strat in TRACKED_STRATEGIES:
                for cap in ACCOUNTS_EUR:
                    key = f"{strat}_{int(cap)}"
                    acct_id = f"{strat}_{int(cap)}EUR"
                    cutoffs = [
                        c for c in (
                            wm["account_last_date"].get(acct_id),
                            wm["system_last_date"],
                            prev_as_of,
                        )
                        if c
                    ]
                    append_after = max(cutoffs) if cutoffs else None
                    existing_ev = wm["account_events"].get(acct_id, []) if append_after is not None else None
                    accounts[key] = _replay_account_2026(
                        dataset,
                        latest_sig["signals_obj"],
                        strat,
                        cap,
                        LEDGER_PATH,
                        "live_sync",
                        append_after_date=append_after,
                        existing_events=existing_ev,
                    )

    # Enregistrement horodate du controle live/replay dans le ledger chaine SHA-256
    append_chained_entry(
        LEDGER_PATH,
        {
            "mode": mode,
            "account": "SYSTEM_CLOCK_GATE",
            "date": latest_sig["as_of_euronext_date"],
            "event": "CLOCK_CHECK",
            "symbol": "EURONEXT",
            "qty": 0,
            "price_eur": latest_sig["cw8_close_eur"],
            "gross_eur": 0.0,
            "fee_eur": 0.0,
            "cash_after_eur": 0.0,
            "clock_decision": clk["decision"],
            "ml_p_stress": latest_sig["ml_p_stress"],
            "vol_overlay_w": latest_sig["vol_overlay_raw_cw8_weight"],
        },
    )

    ok_c, n_c, head_c = verify_chain(LEDGER_PATH)
    clean_sig = {k: v for k, v in latest_sig.items() if k != "signals_obj"}

    state = {
        "version": "V2.9",
        "mode": mode,
        "generated_utc": datetime.now(UTC).isoformat(),
        "primary_strategy": PRIMARY_STRATEGY,
        "tracked_strategies": TRACKED_STRATEGIES,
        "cash_mode": CASH_MODE,
        "live_clock_check": clk,
        "latest_signals": clean_sig,
        "accounts": accounts,
        "ledger_chain": {
            "path": "PRIVE/paper_v29_ledger.jsonl",
            "ok": ok_c,
            "entries": n_c,
            "head_sha256": head_c,
        },
    }

    ALERTS_DIR.mkdir(parents=True, exist_ok=True)
    ticket_md = render_ticket_v29(state)
    TICKET_PATH.write_text(ticket_md, encoding="utf-8")
    state["ticket_markdown"] = ticket_md

    STATE_PATH.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if notify:
        not28.notify_if_configured(TICKET_PATH)

    return state


def main() -> None:
    parser = argparse.ArgumentParser(description="QuantLab V2.9 - Paper Trading PEA Low-Turnover.")
    parser.add_argument("--mode", choices=["live", "replay"], default="live")
    parser.add_argument("--reset", action="store_true")
    parser.add_argument("--notify", action="store_true")
    args = parser.parse_args()
    st = run_paper_v29(mode=args.mode, reset=args.reset, notify=args.notify)
    print(
        f"Paper V2.9 OK ({args.mode}) | Horloge={st['live_clock_check']['decision']} | "
        f"ML p_stress={st['latest_signals']['ml_p_stress']*100:.1f}% | "
        f"VOL_OVERLAY w={st['latest_signals']['vol_overlay_raw_cw8_weight']*100:.1f}% | "
        f"Ledger={st['ledger_chain']['entries']} entrees SHA-256 OK"
    )


if __name__ == "__main__":
    main()
