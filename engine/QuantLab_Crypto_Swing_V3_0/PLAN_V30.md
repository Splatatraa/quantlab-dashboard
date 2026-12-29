# QuantLab V3.0 — Protocole Pré-Enregistré (Gelé) · Bot Crypto Spot EUR Swing Daily/Weekly (100 € virtuels)

**Date de gel du protocole :** 29 décembre 2026  
**Statut :** Pré-enregistré AVANT toute exécution OOS (empreinte cryptographique figée dans `PLAN_V30.sha256`).  
**Règle absolue d'intégrité :** Aucun fichier des versions V1.7 à V2.9 n'est modifié. `Interface/` (V2.9) est sauvegardé à l'identique dans `Interface_V29/` (`interface29.json`).  
**Gouvernance :** `SIMULATION FICTIVE — AUCUN ORDRE RÉEL`. Zéro clé d'exchange, zéro connexion broker, zéro levier, zéro vente à découvert, suivi 100 % gratuit via données publiques (`yfinance` + API publique Kraken Ticker).

---

## 1. Univers Crypto Spot EUR & Éligibilité Dynamique (Zéro Backfill)

- **Source historique OHLCV journalière (UTC, 365 j/an) :** `yfinance` du `2018-01-01` au `today+1d` (par défaut `--end-date 2026-12-29`, dernière bougie clôturée `2026-12-28`).
- **Univers cœur 2018+ (7 paires spot EUR liquides) :**
  1. `BTC-EUR` (Bitcoin / EUR — référence benchmark `BTC_BH`)
  2. `ETH-EUR` (Ethereum / EUR)
  3. `BNB-EUR` (BNB / EUR)
  4. `XRP-EUR` (XRP / EUR)
  5. `ADA-EUR` (Cardano / EUR)
  6. `LINK-EUR` (Chainlink / EUR)
  7. `LTC-EUR` (Litecoin / EUR)
- **Ajout dynamique 2020+ (zéro backfill, zéro biais de survivance temporel) :**
  8. `SOL-EUR` (Solana / EUR, cotation `yfinance` à partir du `2020-04-10`) : devient éligible dynamiquement **uniquement** lorsque l'actif dispose d'au moins **100 bougies journalières réelles consécutives** (`>= 100` jours observés, sans aucune interpolation ni pré-remplissage avant cotation).
- **Contrôle indépendant de qualité & spreads live :**
  - Audit OHLCV strict : `Low <= min(Open, Close) <= max(Open, Close) <= High`, prix finis strictement positifs, zéro date dupliquée.
  - Requête publique Kraken REST API (`https://api.kraken.com/0/public/Ticker?pair=XXBTZEUR,XETHZEUR,SOLEUR`, zéro clé API) pour mesurer les spreads bid/ask réels en EUR et croiser les cours avec `yfinance` (repli gracieux si hors ligne ou rate-limit).

---

## 2. Découpage Temporel Strict (Holdout OOS 100 % Vierge)

Aucune stratégie Crypto EUR n'ayant jamais été évaluée dans QuantLab V1.7–V2.9, la période `2022-01-01 → 2026-12-28` constitue un **holdout hors-échantillon 100 % vierge de 5 années complètes (~1 825 jours)** :

| Fenêtre | Période UTC | Durée | Rôle méthodologique |
|---|---|---|---|
| `warmup` | `2018-01-01 → 2018-12-31` | 365 j | Chauffe des moyennes mobiles, ATR, RSI et historique ML |
| `is_2019_2021` | `2019-01-01 → 2021-12-31` | 1 096 j (3 ans) | Référence In-Sample (bull market 2020–2021) |
| `oos_2022_2026` | `2022-01-01 → 2026-12-28` | ~1 823 j (5 ans) | **Holdout OOS 100 % VIERGE** (débute dans le krach 2022 −75 %, couvre 2023–2026) |
| `full_2019_2026` | `2019-01-01 → 2026-12-28` | ~2 919 j (8 ans) | Période complète multi-cycles (référence globale) |

---

## 3. Physique d'Exécution Spot EUR Réaliste (100 € & 1 000 €)

- **Spot Long-Only strict :** aucun levier, aucune vente à découvert, aucun prêt sur marge, aucun solde espèces négatif.
- **Capitaux testés :** **100 €** (objectif principal fun/apprentissage) et **1 000 €** (comparaison d'échelle).
- **Quantités & taille minimale :** quantités fractionnaires arrondies à l'inférieur au pas de `1e-6`, ordre minimum `5,00 €` (les liquidations totales de position résiduelle sont toujours autorisées même si le reliquat passe sous `5 €`).
- **Règlement :** `T+0` instantané (standard exchange crypto spot).
- **Causalité des signaux :** toute décision prise à la clôture `Close[t]` (UTC `23:59`) est exécutée à l'ouverture `Open[t+1]` (ou `Open[t+2]` en profil `stress`).
- **Stop-Loss intrajournalier & Trailing Stop sans biais d'ordre H/L :**
  - Le stop-loss / trailing stop actif pour le jour `t` est calculé **strictement à partir des données `<= t-1`** (jamais mis à jour avec `High[t]` avant de tester `Low[t]`).
  - Déclenchement intrajournalier : si `Low[t] <= stop_price` :
    - Si `Open[t] < stop_price` (gap baissier) : exécution à `Open[t]`.
    - Sinon : exécution à `stop_price` (en profil `stress` : exécution pessimiste à `Low[t]`).
  - Mise à jour du trailing stop : effectuée **strictement à `Close[t]`** pour le jour suivant `t+1` (uniquement à la hausse, `stop_new = max(stop_old, ref_close - k * ATR14)` ou `max(stop_old, peak_close * (1 - pct))`), éliminant tout biais d'ordre intrajournalier High/Low.
- **Profils de frais & slippage (par côté, achat et vente) :**
  1. `spot_pro` (Base — Kraken Pro / Binance Spot) : `0,10 %` commission + `0,05 %` demi-spread/slippage = **`0,15 %` par côté** (`0,30 %` aller-retour).
  2. `spot_standard` (Retail / taker standard) : `0,26 %` taker + `0,05 %` spread = **`0,31 %` par côté** (`0,62 %` aller-retour).
  3. `stress` (Stress ×2 + J+2 + stop au plus bas) : **`0,30 %` par côté**, retard supplémentaire d'un jour (`J+2`), stops exécutés au **`Low[t]`** journalier.

---

## 4. Cinq Stratégies Daily/Weekly Figées (Zéro Optimisation OOS) & Benchmarks

Toutes les règles et paramètres ci-dessous sont définitivement figés avant le premier lancement :

1. **`DONCHIAN_DAILY` (Daily Turtle Breakout) :**
   - Univers : toutes les cryptos EUR éligibles (`>= 100` jours réels).
   - Slots : maximum **3 positions** équipondérées (~`33,3 %` du capital chacune).
   - Entrée (signal à `Close[t]`, exécution `Open[t+1]`) : `Close[t] > max(High[t-20..t-1])` ET `Close[t] > SMA50[t]`. En cas de candidats multiples > slots libres, classement déterministe par force de cassure `(Close[t] / max(High[t-20..t-1]) - 1)` décroissante.
   - Sortie : `Close[t] < min(Low[t-10..t-1])` (exécution `Open[t+1]`) OU trailing stop intrajournalier `2,5 × ATR(14)` (mis à jour à `Close[t]` pour `t+1`).

2. **`EMA_TREND_DAILY` (Daily Trend Following BTC & ETH) :**
   - Univers : `BTC-EUR` et `ETH-EUR` (allocation cible **50 % / 50 %** indépendante par actif).
   - Entrée : `EMA20[t] > EMA50[t]` ET `Close[t] > EMA50[t]`.
   - Sortie : `EMA20[t] < EMA50[t]` OU trailing stop intrajournalier `3,0 × ATR(14)` (mis à jour à `Close[t]` pour `t+1`).

3. **`WEEKLY_MOMENTUM_TOP2` (Rotation Hebdomadaire Lundi 00:00 UTC) :**
   - Décision : chaque dimanche clôture (pour exécution **Lundi `00:00 UTC` `Open[t+1]`**), plus protection stop-loss quotidienne.
   - Score : momentum ajusté du risque sur 30 jours `ret30 / vol30` (annualisé ou quotidien, ordre strictement identique), avec filtre absolu `ret30 > 0` ET `Close[t] > SMA50[t]`.
   - Sélection Top-2 avec **hystérésis 1 rang (keep-buffer)** : un actif déjà détenu dont le filtre absolu reste positif et qui se classe dans le **Top 3** est conservé en priorité avant d'admettre un nouvel entrant, dans la limite de 2 slots (50 % / 50 %).
   - Protection quotidienne : trailing stop intrajournalier `−15 %` depuis le plus haut clôture depuis l'entrée (mis à jour à `Close[t]` pour `t+1`).

4. **`RSI_PULLBACK_DAILY` (Rebond Court Terme en Tendance Haussière) :**
   - Univers : toutes les cryptos EUR éligibles (`>= 100` jours réels).
   - Slots : maximum **2 positions** (50 % / 50 %).
   - Entrée : `Close[t] > SMA100[t]` ET `RSI(7)[t] < 30` (classement par `RSI(7)` croissant en cas de candidats multiples).
   - Sortie : `RSI(7)[t] > 65` OU stop-loss fixe `−12 %` (intrajournalier depuis le prix d'entrée) OU stop temporel après **14 jours** de détention.

5. **`ML_CRYPTO_SWING_WF` (Classifieur Logistique Walk-Forward L2 Purgé 7j) :**
   - Modèle : régression logistique L2 (`L2 = 25,0`, implémentation pure NumPy/SciPy L-BFGS-B, standardisation causale `<= t_train_max`).
   - Cible binaire : `y_i = 1` si le rendement futur sur 7 jours `Close[i+7]/Close[i] - 1 > 0`, sinon `0`.
   - **Purge / Embargo strict de 7 jours :** pour toute décision au jour `t`, l'ensemble d'entraînement en fenêtre croissante est strictement restreint aux dates `s <= t - 7` (ainsi le dernier label `Close[s+7]` ne dépasse jamais `Close[t]`, zéro fuite temporelle). Entraînement périodique hebdomadaire (chaque dimanche) sur les paires éligibles empilées.
   - **10 variables causales strictes (`<= t`) :** rendements `7j`, `21j`, `60j`, volatilité réalisée `14j`, `30j`, `RSI(14)`, distance relative à `SMA50` et `SMA100`, drawdown depuis le plus haut `90j`, et tendance globale `BTC` (`Close_BTC / SMA50_BTC - 1`).
   - Allocation (réévaluation hebdomadaire / quotidienne sur sorties stop) : Top-2 actifs éligibles ayant `p_up > 0,55` (50 % / 50 %), protégés par un trailing stop `2,5 × ATR(14)` mis à jour à `Close[t]` pour `t+1`.

- **Benchmarks témoins (3) :**
  - `BTC_BH` : Buy & Hold 100 % `BTC-EUR`.
  - `EW_CRYPTO_BH` : Panier équipondéré sur toutes les cryptos EUR éligibles, rééquilibré trimestriellement.
  - `CASH_EUR` : 100 % espèces EUR (rendement `0 %`).

---

## 5. Tests Statistiques Anti-Biais, Causalité & Verdict Honnête

- **Bootstrap circulaire par blocs :** longueur de bloc `14` jours, `5 000` tirages, graine fixe `20261229`, apparié contre `BTC_BH` sur `2022–2026` (Holdout OOS Vierge) et `2019–2026` (Complet). Annualisation crypto : `365` jours/an.
- **Corrections des tests multiples :**
  - **Holm-Bonferroni** sur les `N = 5` stratégies actives V3.0.
  - **White's Reality Check (max-t bootstrap)** sur les `N = 5` stratégies actives.
  - **Deflated Sharpe Ratio (DSR)** pour `N = 5` (V3.0 seul) ET **`N_cumul = 25`** (cumul historique QuantLab : 10 V2.7 + 5 V2.8 + 5 V2.9 + 5 V3.0).
- **Métriques de trading complètes :** Valeur finale (€), CAGR, Sharpe, Max DD, Calmar, nombre de trades clôturés, Win Rate (%), Profit Factor, Espérance (€/trade), durée moyenne de détention (jours), frais totaux (€).
- **Porte automatisée anti-look-ahead (`causality_gate`) :** la perturbation de tous les prix strictement après le `2024-06-30` DOIT produire une différence exacte de `0,0` sur tous les signaux, probabilités ML, trades et courbes de capital `<= 2024-06-30`.
- **Verdict strict et honnête :** aucune rentabilité réelle n'est revendiquée tant que TOUTES les portes statistiques ne sont pas validées simultanément sur le Holdout OOS vierge `2022–2026` (`p_holm < 0,05`, `White RC p < 0,05`, `DSR(N=25) > 0,95`, borne basse IC 95 % d'excès > 0, survie au profil `stress`). Si une stratégie réduit significativement le drawdown ou améliore le ratio risque/rendement par rapport à `BTC_BH` sans valider l'alpha statistique complet, cela est mentionné de façon factuelle et nuancée sans jamais franchir la ligne du NO-GO argent réel.

---

## 6. Paper Trading 100 € Live, Cloud Quotidien & Interface `#crypto30`

- **Suivi Paper Trading Live (`paper_crypto_v30.py`) :** 4 comptes virtuels de **100 €** suivis côte à côte depuis le `2026-01-01` (puis incrémental jour par jour en `--mode live` avec idempotence par watermark et journal chaîné SHA-256 `PRIVE/paper_crypto_v30_ledger.jsonl`) : `DONCHIAN_DAILY`, `WEEKLY_MOMENTUM_TOP2`, `ML_CRYPTO_SWING_WF`, et `BTC_BH` témoin.
- **Horloge NTP (`horloge.py`) :** en `--mode live`, toute dérive `> 30 s` impose `ABSTENTION_HORLOGE` ; conforme (`HORLOGE_CONFORME`) sur GitHub Actions Ubuntu.
- **Workflow Cloud (`cloud_workflows/quantlab_crypto_daily.yml`) :** tous les jours Lun–Dim à `00:15 UTC` (`cron: '15 0 * * *'`) + `workflow_dispatch`, checkout `ref: main`, mise à jour données + Kraken, `paper_crypto_v30.py --mode live`, `tests_v30.py`, `charts_v30.py`, `interface_v30.py`, alerte optionnelle `notify_v28.py`, `git pull --rebase origin main` avant `git push`.
- **Tableau de bord hors ligne (`Interface/index.html#crypto30`) :** 16e onglet « Bot Crypto 100 € », CSP `connect-src 'none'`, zéro régression sur les 15 onglets V1.8–V2.9.
