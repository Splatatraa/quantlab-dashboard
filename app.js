(() => {
  const $ = (s) => document.querySelector(s);
  const esc = (v) => String(v ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
  const fmt = (x, d = 2) => (x == null || Number.isNaN(Number(x)) ? '—' : Number(x).toLocaleString('fr-FR', { minimumFractionDigits: d, maximumFractionDigits: d }));
  const eur = (x) => (x == null ? '—' : `${fmt(x, 2)} €`);
  const signedEur = (x) => (x == null ? '—' : `${Number(x) >= 0 ? '+' : ''}${fmt(x, 2)} €`);
  const signedPct = (x) => (x == null ? '—' : `${Number(x) >= 0 ? '+' : ''}${fmt(x, 2)} %`);
  const pnlCls = (x) => (x == null ? 'muted' : Number(x) >= 0 ? 'pos' : 'neg');

  const COLORS = {
    DONCHIAN_DAILY: '#38e2b5',
    WEEKLY_MOMENTUM_TOP2: '#58a6ff',
    ML_CRYPTO_SWING_WF: '#b388ff',
    BTC_BH: '#f5b942',
    CARVER_TREND_HRP: '#38e2b5',
    CARVER_HRP_META: '#b388ff',
    PORTFOLIO_60_40_EUR: '#58a6ff',
    CW8_BH: '#f5b942',
    CW8_VOL_OVERLAY: '#38e2b5',
    ML_REGIME_WF: '#b388ff',
    Equities: '#58a6ff',
    Gold: '#f5b942',
    Bonds: '#38e2b5',
    Commodities: '#ff9e64',
    CashYield: '#93a3bd',
    Crypto: '#b388ff',
  };

  let DATA = null;
  let state = {
    tab: 'overview',
    awCap: '100',
    peaCap: '1000',
    tradeSuite: 'ALL',
    tradeQuery: '',
    tradeOnlyPnl: 'ALL',
  };

  function svgChart(curve, order) {
    if (!curve || !curve.dates || !curve.dates.length) return '<div class="muted">Aucune courbe disponible.</div>';
    const dates = curve.dates;
    const keys = (order || Object.keys(curve.series)).filter((k) => Array.isArray(curve.series[k]) && curve.series[k].length === dates.length);
    if (!keys.length) return '<div class="muted">Aucune série disponible.</div>';

    const W = 760, H = 250, padL = 54, padR = 14, padT = 14, padB = 28;
    let minV = Infinity, maxV = -Infinity;
    for (const k of keys) {
      for (const v of curve.series[k]) {
        if (v != null && Number.isFinite(v)) {
          if (v < minV) minV = v;
          if (v > maxV) maxV = v;
        }
      }
    }
    if (!Number.isFinite(minV)) return '';
    if (maxV - minV < 1e-6) { minV -= 1; maxV += 1; }
    const margin = (maxV - minV) * 0.08;
    minV -= margin;
    maxV += margin;

    const xAt = (i) => padL + (i / Math.max(1, dates.length - 1)) * (W - padL - padR);
    const yAt = (v) => padT + (1 - (v - minV) / (maxV - minV)) * (H - padT - padB);

    const gridLines = [];
    for (let g = 0; g <= 4; g++) {
      const val = minV + (g / 4) * (maxV - minV);
      const y = yAt(val);
      gridLines.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--border)" stroke-dasharray="3 4"/>`);
      gridLines.push(`<text x="${padL - 8}" y="${(y + 4).toFixed(1)}" fill="var(--muted)" font-size="11" text-anchor="end">${fmt(val, 0)} €</text>`);
    }

    const xTicks = [0, Math.floor(dates.length / 2), dates.length - 1].map((idx) => {
      const x = xAt(idx);
      const anchor = idx === 0 ? 'start' : idx === dates.length - 1 ? 'end' : 'middle';
      return `<text x="${x.toFixed(1)}" y="${H - 6}" fill="var(--muted)" font-size="11" text-anchor="${anchor}">${esc(dates[idx])}</text>`;
    });

    const paths = keys.map((k) => {
      const pts = curve.series[k].map((v, i) => `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}`).join(' ');
      const col = COLORS[k] || '#38e2b5';
      const dash = k.endsWith('_BH') ? ' stroke-dasharray="5 4"' : '';
      return `<polyline fill="none" stroke="${col}" stroke-width="${k.endsWith('_BH') ? '1.8' : '2.4'}"${dash} points="${pts}"/>`;
    });

    const legend = keys.map((k) => {
      const last = curve.series[k][curve.series[k].length - 1];
      const col = COLORS[k] || '#38e2b5';
      return `<span class="legend-item"><i class="swatch" style="background:${col}"></i><strong>${esc(k)}</strong>&nbsp;${eur(last)}</span>`;
    }).join('');

    return `<div class="chart-wrap">
      <svg class="chart-svg" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none" role="img" aria-label="Courbe de capital">
        ${gridLines.join('')}${xTicks.join('')}${paths.join('')}
      </svg>
      <div class="legend">${legend}</div>
    </div>`;
  }

  function renderAllocBar(weights) {
    const entries = Object.entries(weights || {}).filter(([, v]) => v > 0);
    const bar = entries.map(([k, v]) => `<div class="alloc-seg" style="width:${v}%;background:${COLORS[k] || '#58a6ff'}" title="${esc(k)}: ${fmt(v, 1)} %"></div>`).join('');
    const labels = Object.entries(weights || {}).map(([k, v]) =>
      `<span class="legend-item"><i class="swatch" style="background:${COLORS[k] || '#58a6ff'}"></i>${esc(k)}&nbsp;<strong>${fmt(v, 1)} %</strong></span>`
    ).join('');
    return `<div class="alloc-bar">${bar}</div><div class="legend">${labels}</div>`;
  }

  function renderOverview() {
    const c = DATA.v30_crypto;
    const aw = DATA.v40_allweather;
    const pea = DATA.v29_pea;
    const don = c.accounts.DONCHIAN_DAILY;
    const btc = c.accounts.BTC_BH;
    const awHrp = aw.capitals['100'].accounts.CARVER_TREND_HRP;
    const awMeta = aw.capitals['100'].accounts.CARVER_HRP_META;
    const peaVol = pea.accounts.CW8_VOL_OVERLAY_1000;
    const gate = aw.crypto_bear_gate;

    const latestTrades = DATA.master_trades.slice(0, 8).map((t) => `<tr>
      <td>${esc(t.exit_date)}</td>
      <td><span class="pill pill-info">${esc(t.suite)}</span></td>
      <td><strong>${esc(t.bot)}</strong></td>
      <td>${esc(t.symbol)}</td>
      <td>${esc(t.reason)}</td>
      <td class="num ${pnlCls(t.net_pnl_eur)}">${t.net_pnl_eur == null ? (t.notional_eur != null ? eur(t.notional_eur) : '—') : signedEur(t.net_pnl_eur)}</td>
    </tr>`).join('');

    return `
      <div class="banner">
        <div><strong>Paper Trading Cloud Actif</strong> · Verdict scientifique actuel : <strong>${esc(DATA.meta.verdict)}</strong></div>
        <span class="pill ${gate.active ? 'pill-danger' : 'pill-ok'}">${gate.active ? 'BEAR GATE CRYPTO ACTIVE (BTC < SMA200 → 0%)' : 'CRYPTO REGIME HAUSSIER'}</span>
      </div>

      <div class="grid-4">
        <div class="card">
          <div class="kpi-label">Bot Crypto Daily (100 €)</div>
          <div class="kpi-val">${eur(don.equity_eur)}</div>
          <div class="kpi-sub"><span class="${pnlCls(don.pnl_eur)}">${signedPct(don.return_pct)}</span> vs BTC <span class="${pnlCls(btc.pnl_eur)}">${signedPct(btc.return_pct)}</span></div>
        </div>
        <div class="card">
          <div class="kpi-label">All-Weather V4 Meta (100 €)</div>
          <div class="kpi-val">${eur(awMeta.equity_eur)}</div>
          <div class="kpi-sub"><span class="${pnlCls(awMeta.pnl_eur)}">${signedPct(awMeta.return_pct)}</span> · Max DD ${fmt(awMeta.max_dd_pct, 1)} %</div>
        </div>
        <div class="card">
          <div class="kpi-label">PEA Low-Turnover (1 000 €)</div>
          <div class="kpi-val">${eur(peaVol.equity_eur)}</div>
          <div class="kpi-sub"><span class="${pnlCls(peaVol.pnl_eur)}">${signedPct(peaVol.return_pct)}</span> · CW8 ${eur(pea.signals.cw8_close)}</div>
        </div>
        <div class="card">
          <div class="kpi-label">Bitcoin EUR · Gate 200j</div>
          <div class="kpi-val">${eur(gate.btc_close_eur)}</div>
          <div class="kpi-sub">SMA200 : ${eur(gate.btc_sma200_eur)} · VIX : ${fmt(pea.signals.vix_lag1, 2)}</div>
        </div>
      </div>

      <div class="grid-2">
        <div class="card">
          <div class="card-head">
            <h2>Crypto 100 € · Courbe 2026</h2>
            <span class="pill pill-ok">7j/7 · 00h15 UTC</span>
          </div>
          ${svgChart(c.curves_2026, ['DONCHIAN_DAILY', 'ML_CRYPTO_SWING_WF', 'WEEKLY_MOMENTUM_TOP2', 'BTC_BH'])}
        </div>
        <div class="card">
          <div class="card-head">
            <h2>All-Weather V4 · Répartition Live EUR</h2>
            <span class="pill pill-info">Lun–Ven · 17h45 UTC</span>
          </div>
          <h3>CARVER_TREND_HRP (${eur(awHrp.equity_eur)} / 100 €)</h3>
          ${renderAllocBar(aw.class_weights_hrp)}
          <h3 style="margin-top:16px">CARVER_HRP_META (${eur(awMeta.equity_eur)} / 100 €)</h3>
          ${renderAllocBar(aw.class_weights_meta)}
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Derniers trades & opérations cloud</h2>
          <span class="muted" style="font-size:12px">Journaux chaînés SHA-256 : Crypto (${c.ledger.entries}) · All-Weather (${aw.ledger.entries}) · PEA (${pea.ledger.entries})</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Date</th><th>Suite</th><th>Bot</th><th>Actif</th><th>Signal / Raison</th><th class="num">PnL / Montant</th></tr></thead>
            <tbody>${latestTrades}</tbody>
          </table>
        </div>
      </div>`;
  }

  function renderCrypto() {
    const c = DATA.v30_crypto;
    const accList = ['DONCHIAN_DAILY', 'ML_CRYPTO_SWING_WF', 'WEEKLY_MOMENTUM_TOP2', 'BTC_BH'].map((k) => c.accounts[k]);

    const cards = accList.map((a) => `
      <div class="card">
        <div class="kpi-label">${esc(a.strategy)}</div>
        <div class="kpi-val">${eur(a.equity_eur)}</div>
        <div class="kpi-sub"><span class="${pnlCls(a.pnl_eur)}">${signedEur(a.pnl_eur)} (${signedPct(a.return_pct)})</span></div>
        <div class="kpi-sub">Max DD ${fmt(a.max_dd_pct, 1)} % · Trades ${a.closed_trades} · Win ${fmt(a.win_rate_pct, 0)} %</div>
      </div>`).join('');

    const openRows = accList.flatMap((a) => a.open_positions.map((p) => `<tr>
      <td><strong>${esc(a.strategy)}</strong></td>
      <td>${esc(p.symbol)}</td>
      <td>${esc(p.entry_date)}</td>
      <td class="num">${eur(p.entry_price)}</td>
      <td class="num">${eur(p.last_close)}</td>
      <td class="num">${eur(p.value_eur)}</td>
      <td class="num ${pnlCls(p.pnl_eur)}">${signedEur(p.pnl_eur)} (${signedPct(p.pnl_pct)})</td>
      <td class="num">${p.stop_price ? `${eur(p.stop_price)} (${fmt(p.stop_dist_pct, 1)} %)` : '—'}</td>
    </tr>`)).join('');

    const oosRows = (c.oos_2022_2026 || []).map((r) => `<tr>
      <td><strong>${esc(r.strategy)}</strong></td>
      <td class="num">${eur(r.final_pro)}</td>
      <td class="num">${eur(r.final_std)}</td>
      <td class="num ${pnlCls(r.cagr_pct)}">${signedPct(r.cagr_pct)}</td>
      <td class="num">${fmt(r.sharpe, 2)}</td>
      <td class="num">${fmt(r.max_dd_pct, 1)} %</td>
      <td class="num">${r.trades}</td>
      <td class="num">${fmt(r.win_rate_pct, 1)} %</td>
      <td class="num">${fmt(r.profit_factor, 2)}</td>
      <td><span class="pill ${r.verdict === 'Reference' ? 'pill-info' : 'pill-warn'}">${esc(r.verdict)}</span></td>
    </tr>`).join('');

    const krakenPills = (c.kraken.pairs || []).map((p) =>
      `<span class="pill pill-ok">${esc(p.symbol)} · ${eur(p.bid)} / ${eur(p.ask)} (${fmt(p.spread_bps, 2)} pb)</span>`
    ).join(' ');

    return `
      <div class="grid-4">${cards}</div>

      <div class="card">
        <div class="card-head">
          <h2>Évolution des 100 € virtuels en 2026 (Spot Pro 0,15 %/sens)</h2>
          <span class="pill ${c.clock.valid ? 'pill-ok' : 'pill-warn'}">Horloge ${esc(c.clock.decision)} (${fmt(c.clock.drift_s, 2)} s)</span>
        </div>
        ${svgChart(c.curves_2026, ['DONCHIAN_DAILY', 'ML_CRYPTO_SWING_WF', 'WEEKLY_MOMENTUM_TOP2', 'BTC_BH'])}
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Positions ouvertes & Stop-Loss actifs (au ${esc(c.as_of)})</h2>
          <span class="muted" style="font-size:12px">Demi-spread live Kraken : ${fmt(c.kraken.avg_half_spread_bps, 2)} pb</span>
        </div>
        <div style="margin-bottom:10px;display:flex;flex-wrap:wrap;gap:6px">${krakenPills}</div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Bot</th><th>Paire</th><th>Entrée</th><th class="num">Prix Entrée</th><th class="num">Dernier</th><th class="num">Valeur</th><th class="num">PnL Latent</th><th class="num">Stop Actif</th></tr></thead>
            <tbody>${openRows || '<tr><td colspan="8" class="muted">Aucune position ouverte (100 % espèces EUR).</td></tr>'}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Backtest Holdout OOS 100 % Vierge (2022–2026, 5 ans · 100 € départ)</h2>
          <span class="pill pill-warn">Krach 2022 (−75 %) inclus</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Stratégie</th><th class="num">Final Pro</th><th class="num">Final Std</th><th class="num">CAGR</th><th class="num">Sharpe</th><th class="num">Max DD</th><th class="num">Trades</th><th class="num">Win Rate</th><th class="num">PF</th><th>Verdict</th></tr></thead>
            <tbody>${oosRows}</tbody>
          </table>
        </div>
      </div>`;
  }

  function renderAllWeather() {
    const aw = DATA.v40_allweather;
    const cap = state.awCap;
    const blk = aw.capitals[cap];
    const order = ['CARVER_TREND_HRP', 'CARVER_HRP_META', 'PORTFOLIO_60_40_EUR', 'CW8_BH'];
    const cards = order.map((k) => {
      const a = blk.accounts[k];
      return `<div class="card">
        <div class="kpi-label">${esc(k)} (${cap} €)</div>
        <div class="kpi-val">${eur(a.equity_eur)}</div>
        <div class="kpi-sub"><span class="${pnlCls(a.pnl_eur)}">${signedEur(a.pnl_eur)} (${signedPct(a.return_pct)})</span></div>
        <div class="kpi-sub">Max DD ${fmt(a.max_dd_pct, 1)} % · Frais ${eur(a.fees_eur)} · Ordres ${a.orders}</div>
      </div>`;
    }).join('');

    const posRows = blk.accounts.CARVER_TREND_HRP.open_positions.map((p) => `<tr>
      <td><strong>${esc(p.symbol)}</strong></td>
      <td>${esc(p.name)}</td>
      <td><span class="pill pill-info">${esc(p.asset_class)}</span></td>
      <td class="num">${fmt(p.weight_pct, 1)} %</td>
      <td class="num">${eur(p.last_close)}</td>
      <td class="num">${eur(p.value_eur)}</td>
      <td class="num ${pnlCls(p.pnl_eur)}">${signedEur(p.pnl_eur)}</td>
    </tr>`).join('');

    const instRows = (aw.institutional.us_20y || []).map((r) => `<tr>
      <td><strong>${esc(r.strategy)}</strong></td>
      <td class="num">${fmt(r.final_1000, 2)} $</td>
      <td class="num ${pnlCls(r.cagr_pct)}">${signedPct(r.cagr_pct)}</td>
      <td class="num">${fmt(r.vol_pct, 1)} %</td>
      <td class="num">${fmt(r.sharpe, 2)}</td>
      <td class="num">${fmt(r.max_dd_pct, 1)} %</td>
      <td class="num">${fmt(r.calmar, 2)}</td>
      <td class="num">${fmt(r.hlz_tstat, 2)}</td>
      <td class="num">${fmt(r.dsr_30, 3)}</td>
    </tr>`).join('');

    const cpcvUS = aw.institutional.cpcv.us_20y || {};
    const cpcvEU = aw.institutional.cpcv.eu_16y || {};

    return `
      <div class="controls">
        <label class="muted">Capital virtuel :</label>
        <select id="awCapSel">
          <option value="100" ${cap === '100' ? 'selected' : ''}>100 €</option>
          <option value="1000" ${cap === '1000' ? 'selected' : ''}>1 000 €</option>
        </select>
        <span class="pill ${aw.crypto_bear_gate.active ? 'pill-danger' : 'pill-ok'}">${esc(aw.crypto_bear_gate.label)}</span>
        <span class="pill pill-ok">CPCV PBO : US ${fmt(cpcvUS.pbo_pct, 2)} % · EU ${fmt(cpcvEU.pbo_pct, 2)} %</span>
      </div>

      <div class="grid-4">${cards}</div>

      <div class="card">
        <div class="card-head">
          <h2>Courbe All-Weather 2026 (${cap} € · EU-UCITS EUR)</h2>
          <span class="muted" style="font-size:12px">Dernière séance : ${esc(aw.as_of)}</span>
        </div>
        ${svgChart(blk.curves, order)}
      </div>

      <div class="card">
        <div class="card-head"><h2>Positions Actuelles (${cap} € · CARVER_TREND_HRP)</h2></div>
        ${renderAllocBar(aw.class_weights_hrp)}
        <div class="table-scroll" style="margin-top:12px">
          <table>
            <thead><tr><th>Actif</th><th>Nom</th><th>Classe</th><th class="num">Poids</th><th class="num">Clôture</th><th class="num">Valeur</th><th class="num">PnL Latent</th></tr></thead>
            <tbody>${posRows}</tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Stress-Test Académique 19 ans (US 2008–2026, krach 2008 inclus · 1 000 $)</h2>
          <span class="pill pill-info">CPCV 70 splits · PBO ${fmt(cpcvUS.pbo_pct, 2)} %</span>
        </div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Stratégie</th><th class="num">Final</th><th class="num">CAGR</th><th class="num">Vol</th><th class="num">Sharpe</th><th class="num">Max DD</th><th class="num">Calmar</th><th class="num">HLZ t-stat</th><th class="num">DSR (N=30)</th></tr></thead>
            <tbody>${instRows}</tbody>
          </table>
        </div>
      </div>`;
  }

  function renderPEA() {
    const pea = DATA.v29_pea;
    const cap = state.peaCap;
    const sig = pea.signals;
    const volAcc = pea.accounts[`CW8_VOL_OVERLAY_${cap}`];
    const mlAcc = pea.accounts[`ML_REGIME_WF_${cap}`];

    return `
      <div class="controls">
        <label class="muted">Capital PEA virtuel :</label>
        <select id="peaCapSel">
          <option value="1000" ${cap === '1000' ? 'selected' : ''}>1 000 €</option>
          <option value="10000" ${cap === '10000' ? 'selected' : ''}>10 000 €</option>
        </select>
        <span class="pill ${sig.is_month_end ? 'pill-warn' : 'pill-info'}">${sig.is_month_end ? 'JOUR DE RÉÉQUILIBRAGE' : `Prochain rééquilibrage : ${esc(sig.next_rebalance)}`}</span>
      </div>

      <div class="grid-4">
        <div class="card">
          <div class="kpi-label">CW8_VOL_OVERLAY (${cap} €)</div>
          <div class="kpi-val">${eur(volAcc.equity_eur)}</div>
          <div class="kpi-sub"><span class="${pnlCls(volAcc.pnl_eur)}">${signedEur(volAcc.pnl_eur)} (${signedPct(volAcc.return_pct)})</span> · Frais ${eur(volAcc.fees_eur)}</div>
        </div>
        <div class="card">
          <div class="kpi-label">ML_REGIME_WF (${cap} €)</div>
          <div class="kpi-val">${eur(mlAcc.equity_eur)}</div>
          <div class="kpi-sub"><span class="${pnlCls(mlAcc.pnl_eur)}">${signedEur(mlAcc.pnl_eur)} (${signedPct(mlAcc.return_pct)})</span> · Frais ${eur(mlAcc.fees_eur)}</div>
        </div>
        <div class="card">
          <div class="kpi-label">CW8.PA (MSCI World)</div>
          <div class="kpi-val">${eur(sig.cw8_close)}</div>
          <div class="kpi-sub">SMA200 : ${eur(sig.cw8_sma200)} · Vol : ${fmt(sig.cw8_vol_pct, 1)} %</div>
        </div>
        <div class="card">
          <div class="kpi-label">Jauge Stress ML 21j</div>
          <div class="kpi-val">${fmt(sig.ml_p_stress_pct, 1)} %</div>
          <div class="kpi-sub">Cible CW8 ML : ${fmt(sig.ml_cw8_target_pct, 1)} % · Vol : ${fmt(sig.vol_cw8_target_pct, 1)} %</div>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Courbe PEA V2.9 2026 (${cap} € · Mode €STR)</h2>
          <span class="pill ${pea.clock.valid ? 'pill-ok' : 'pill-warn'}">Horloge ${esc(pea.clock.decision)}</span>
        </div>
        ${svgChart(pea.curves_2026[cap], ['CW8_VOL_OVERLAY', 'ML_REGIME_WF'])}
      </div>

      <div class="card">
        <div class="card-head"><h2>Ticket Copilote PEA (Simulation uniquement · Aucun ordre envoyé)</h2></div>
        <p class="muted" style="margin:0;font-size:13px">
          Séance Euronext : <strong>${esc(sig.as_of)}</strong> · Règlement T+2 : <strong>${esc(sig.next_settlement_t2)}</strong> ·
          VIX (t−1) : <strong>${fmt(sig.vix_lag1, 2)}</strong> · Pente taux US : <strong>${fmt(sig.yc_slope, 3)}</strong> ·
          Statut du jour : <strong>${sig.is_month_end ? 'Fin de mois — rééquilibrage vérifié' : 'Hors fin de mois — aucun ordre à passer'}</strong>.
        </p>
      </div>`;
  }

  function renderTrades() {
    const q = state.tradeQuery.trim().toLowerCase();
    const filtered = DATA.master_trades.filter((t) => {
      if (state.tradeSuite !== 'ALL' && t.suite !== state.tradeSuite) return false;
      if (state.tradeOnlyPnl === 'WIN' && !(t.net_pnl_eur > 0)) return false;
      if (state.tradeOnlyPnl === 'LOSS' && !(t.net_pnl_eur <= 0)) return false;
      if (q && !`${t.bot} ${t.symbol} ${t.reason} ${t.suite}`.toLowerCase().includes(q)) return false;
      return true;
    });

    const rows = filtered.map((t) => `<tr>
      <td>${esc(t.exit_date)}</td>
      <td><span class="pill pill-info">${esc(t.suite)}</span></td>
      <td><strong>${esc(t.bot)}</strong></td>
      <td>${esc(t.symbol)}</td>
      <td>${esc(t.side || (t.hold_days ? `${t.hold_days} j` : '—'))}</td>
      <td class="num">${eur(t.entry_price)}</td>
      <td class="num">${eur(t.exit_price)}</td>
      <td>${esc(t.reason)}</td>
      <td class="num">${eur(t.fees_eur)}</td>
      <td class="num ${pnlCls(t.net_pnl_eur)}">${t.net_pnl_eur == null ? (t.notional_eur != null ? eur(t.notional_eur) : '—') : `${signedEur(t.net_pnl_eur)} (${signedPct(t.net_return_pct)})`}</td>
    </tr>`).join('');

    return `
      <div class="card">
        <div class="card-head">
          <h2>Journal Unifié des Trades (${filtered.length} affichés)</h2>
        </div>
        <div class="controls">
          <select id="trSuite">
            <option value="ALL" ${state.tradeSuite === 'ALL' ? 'selected' : ''}>Toutes les suites</option>
            <option value="Crypto V3.0" ${state.tradeSuite === 'Crypto V3.0' ? 'selected' : ''}>Crypto V3.0 (100 €)</option>
            <option value="All-Weather V4.0" ${state.tradeSuite === 'All-Weather V4.0' ? 'selected' : ''}>All-Weather V4.0</option>
          </select>
          <select id="trPnl">
            <option value="ALL" ${state.tradeOnlyPnl === 'ALL' ? 'selected' : ''}>Tous résultats</option>
            <option value="WIN" ${state.tradeOnlyPnl === 'WIN' ? 'selected' : ''}>Gagnants uniquement</option>
            <option value="LOSS" ${state.tradeOnlyPnl === 'LOSS' ? 'selected' : ''}>Perdants uniquement</option>
          </select>
          <input id="trSearch" type="search" placeholder="Filtrer actif, bot, stop…" value="${esc(state.tradeQuery)}">
        </div>
        <div class="table-scroll">
          <table>
            <thead><tr><th>Date</th><th>Suite</th><th>Bot</th><th>Actif</th><th>Durée / Sens</th><th class="num">Entrée</th><th class="num">Sortie</th><th>Signal / Stop</th><th class="num">Frais</th><th class="num">PnL Net / Notionnel</th></tr></thead>
            <tbody>${rows || '<tr><td colspan="10" class="muted">Aucun trade ne correspond au filtre.</td></tr>'}</tbody>
          </table>
        </div>
      </div>`;
  }

  function render() {
    if (!DATA) return;
    document.querySelectorAll('.tab').forEach((btn) => {
      const active = btn.dataset.tab === state.tab;
      btn.classList.toggle('active', active);
      btn.setAttribute('aria-selected', String(active));
    });

    const app = $('#app');
    if (state.tab === 'overview') app.innerHTML = renderOverview();
    else if (state.tab === 'crypto') app.innerHTML = renderCrypto();
    else if (state.tab === 'allweather') app.innerHTML = renderAllWeather();
    else if (state.tab === 'pea') app.innerHTML = renderPEA();
    else app.innerHTML = renderTrades();

    const awSel = $('#awCapSel');
    if (awSel) awSel.onchange = (e) => { state.awCap = e.target.value; render(); };
    const peaSel = $('#peaCapSel');
    if (peaSel) peaSel.onchange = (e) => { state.peaCap = e.target.value; render(); };
    const trSuite = $('#trSuite');
    if (trSuite) trSuite.onchange = (e) => { state.tradeSuite = e.target.value; render(); };
    const trPnl = $('#trPnl');
    if (trPnl) trPnl.onchange = (e) => { state.tradeOnlyPnl = e.target.value; render(); };
    const trSearch = $('#trSearch');
    if (trSearch) trSearch.oninput = (e) => { state.tradeQuery = e.target.value; render(); };
  }

  document.querySelectorAll('.tab').forEach((btn) => {
    btn.onclick = () => { state.tab = btn.dataset.tab; render(); };
  });

  $('#themeToggle').onclick = () => {
    document.body.classList.toggle('light');
    $('#themeToggle').textContent = document.body.classList.contains('light') ? '🌙' : '☀️';
  };

  fetch('data/live_dashboard.json', { cache: 'no-store' })
    .then((r) => {
      if (!r.ok) throw new Error(`HTTP ${r.status}`);
      return r.json();
    })
    .then((d) => {
      DATA = d;
      const dt = d.meta.built_utc ? d.meta.built_utc.slice(0, 16).replace('T', ' ') + ' UTC' : '';
      $('#lastUpdate').textContent = `Mis à jour : ${dt} · Séance ${d.meta.as_of_crypto || ''}`;
      render();
    })
    .catch((err) => {
      $('#app').innerHTML = `<div class="card"><h2>Impossible de charger les données live</h2><p class="muted">${esc(err.message)}</p></div>`;
    });
})();
