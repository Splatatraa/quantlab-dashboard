# QuantLab V4.0 — Protocole Pré-Enregistré (Gelé) · Moteur Multi-Actifs All-Weather Institutionnel (Carver + HRP + Triple-Barrier Meta-Labeling + CPCV/PBO)

**Date de gel du protocole :** 29 décembre 2026  
**Statut :** Pré-enregistré et gelé cryptographiquement (`PLAN_V40.sha256`) **AVANT** toute exécution de collecte ou de backtest V4.0.  
**Règle absolue d'intégrité :** Aucun fichier des versions V1.7 à V3.0 n'est modifié. `Interface/` (V3.0, 25 fichiers) est sauvegardé à l'identique dans `QuantLab_AllWeather_V4_0/Interface_V30/` avec son manifeste SHA-256 (`interface30.json`).  
**Gouvernance :** `SIMULATION FICTIVE — AUCUN ORDRE RÉEL`. Zéro clé API courtier, zéro connexion broker, zéro levier (`somme des poids <= 100 %`), zéro vente à découvert (`poids >= 0 %`), données 100 % publiques gratuites (`yfinance`).

---

## 1. Double Univers Multi-Actifs & Causalité Calendaire Stricte

### 1.1 Panel US-20Y (Stress-Test Académique 20 Ans incluant la Crise 2008)
- **Période cible :** `2007-01-01 → 2026-12-29` (fin exclusive `yfinance`, dernière clôture `2026-12-28`, ~5 023 séances alignées sur le calendrier maître `SPY`).
- **9 actifs répartis en 5 classes d'actifs + 1 indicateur macro (`^VIX`) :**
  1. **Actions :** `SPY` (US S&P 500), `EFA` (Développés hors US), `EEM` (Émergents).
  2. **Or & Matières Premières :** `GLD` (Or physique), `DBC` (Panier matières premières diversifiées).
  3. **Obligations Souveraines :** `TLT` (US Treasury 20+ ans), `IEF` (US Treasury 7–10 ans).
  4. **Trésorerie Rémunérée (Safe Cash Yield) :** `SHV` (US T-Bills courts — reçoit automatiquement la part non investie afin que le cash défensif produise un rendement monétaire réel).
  5. **Satellite Crypto Plafonné Dynamique :** `BTC-USD` (cotation depuis `2014-09-17`), **zéro backfill**, éligible uniquement dès lors que `>= 200` séances alignées réelles existent, plafonné à `<= 15 %` du portefeuille et soumis à la **Porte Ours Crypto (`BTC < SMA200 → 0 %`)**.

### 1.2 Panel EU-UCITS (Univers Live Européen PRIIPs EUR — Zéro Frais de Change)
- **Période cible :** `2010-01-01 → 2026-12-29` (dernière clôture `2026-12-28`, ~4 315 séances alignées sur le calendrier maître `CW8.PA` Euronext Paris).
- **11 actifs cotés en EUR + `^VIX` strictement décalé (`t-1`) :**
  1. **Actions EUR :** `CW8.PA` (MSCI World), `MSE.PA` (Euro Stoxx 50), `JPN.PA` (Japon), `AEEM.PA` (Émergents, cotation Nov 2010, éligible dynamiquement `>= 200` séances).
  2. **Or Physique EUR ETC :** `4GLD.DE` (Xetra-Gold Physique EUR).
  3. **Matières Premières EUR UCITS :** `EXXY.DE` (iShares Diversified Commodity Swap EUR).
  4. **Obligations Souveraines EUR UCITS :** `XGLE.DE` (Obligations d'État Zone Euro), `SXRM.DE` (US Treasury 7–10 ans EUR).
  5. **Trésorerie Rémunérée EUR (€STR) :** `XEON.DE` (Xtrackers II EUR Overnight Rate Swap, avec déduction conservatrice explicite de **`-0,10 % / an`** de frais courants/TER dans la simulation).
  6. **Satellite Crypto Spot EUR Plafonné Dynamique :** `BTC-EUR` et `ETH-EUR` (depuis `2018-01-01`, **zéro backfill**, éligibles uniquement dès `>= 200` séances alignées réelles, poche crypto totale plafonnée à **`<= 15 %`** du portefeuille ET coupée immédiatement à **`0 %`** dès que `BTC-EUR < SMA200`).
- **Alignement des jours fériés européens & Zéro fuite US → EU :**
  - Le calendrier maître EU est celui de `CW8.PA` (Euronext Paris). Les jours fériés d'une place unique (ex. Xetra ouvert/fermé par rapport à Euronext) utilisent un **forward-fill strictement causal** (jamais de backward-fill).
  - La série américaine `^VIX` est **strictement décalée d'une séance (`t-1`)** avant toute injection dans les features EU-UCITS au jour `t` : la clôture US du jour `t` (22h00 CET) n'est jamais visible à la clôture européenne du jour `t` (17h30 CET).
- **Contrôle Total Return (Dividendes & Splits) :**
  - Téléchargement avec `auto_adjust=False` et `actions=True` afin d'auditer `Adj Close` contre la série reconstituée `Close + Dividends` (splits inclus) et de consigner l'audit dans `audit_v40.csv` et `PRIVE/manifest_v40.json`.

---

## 2. Briques Institutionnelles Figées (Zéro Optimisation OOS)

### 2.1 Moteur de Prévision Multi-Horizons Carver (Carver 2015 ; Moskowitz et al. 2012 ; Hurst et al. 2017)
Pour chaque actif risqué éligible (`>= 200` séances réelles), à la clôture `t` :
- **Volatilité prix journalière réalisée (36 jours) :** `sigma_price[t] = Close[t] * EWMA_std(r_daily, span=36)` (plancher de sécurité `1e-6 * Close[t]`).
- **3 règles EWMAC + 1 cassure Donchian 40j** avec scalaires théoriques pré-enregistrés de Carver (normalisés pour `E[|forecast|] ≈ 10`) :
  1. `EWMAC(8, 32)` : `(EMA8 - EMA32) / sigma_price * 5.30`
  2. `EWMAC(16, 64)` : `(EMA16 - EMA64) / sigma_price * 3.75`
  3. `EWMAC(32, 128)` : `(EMA32 - EMA128) / sigma_price * 2.65`
  4. `Donchian(40)` : `((Close - 0.5*(High40 + Low40)) / max(High40 - Low40, eps)) * 40.0`
- Chaque composante est écrêtée dans `[0, +20]` (Long-Only strict), combinée à parts égales (`25 %` chacun) avec multiplicateur de diversification de prévision pré-enregistré **`FDM = 1,15`**, puis écrêtée dans **`[0, +20]`**.
- **Porte Ours Crypto (Hard Gate) :** pour tout actif de classe Crypto (`BTC-USD`, `BTC-EUR`, `ETH-EUR`), si `Close_BTC[t] < SMA200_BTC[t]`, la prévision est immédiatement forcée à **`0,0`**, vérifiée **chaque jour** (y compris hors lundi) afin d'éviter toute hémorragie en marché baissier crypto.

### 2.2 Hierarchical Risk Parity — HRP (López de Prado 2016)
- Implémentation pure NumPy/SciPy (`scipy.cluster.hierarchy.linkage(method='single')`) sur la matrice de covariance glissante strictement causale des **126 derniers jours de bourse**.
- Distance de corrélation : `d_ij = sqrt(0.5 * (1 - rho_ij))` → quasi-diagonalisation → bisection récursive par variance inverse de cluster.
- **Plafond de classe Crypto `<= 15 %` :** la somme des poids alloués aux actifs crypto ne dépasse jamais `15 %` du portefeuille (pour `ALLWEATHER_HRP_STATIC`, plafond fixé à `<= 10 %`).

### 2.3 Ciblage de Volatilité (10 %) + Position Inertia (15 %) + Cash Rémunéré
- **Combinaison signal × HRP :** `w_sig_i = w_hrp_i * (forecast_i / 10.0)` (avec plafond crypto `<= 15 %` et somme brute `<= 100 %`).
- **Ciblage de volatilité ex-ante (`target_vol = 10 %` annualisé, Moreira & Muir 2017) :**
  - `sigma_p = sqrt(w^T * Cov_126 * w * 252)`.
  - Facteur d'échelle `scale = min(1.0, 0.10 / sigma_p)` (plafonné à `1,0`, **zéro levier**).
  - Tout reliquat non investi `w_cash = max(0, 1 - sum(w_risky))` est **automatiquement balayé dans l'ETF Cash Rémunéré** (`SHV` sur US-20Y, `XEON.DE` sur EU-UCITS).
- **Fréquence & Inertie de Position (Carver 2015) :**
  - Rééquilibrage planifié **hebdomadaire (lundi, décision clôture précédente → exécution `Open[t+1]`)** avec **zone morte (deadband) de `15 %`** : un ajustement n'est transmis que si l'écart relatif par actif dépasse `15 %` (`|w_target - w_curr| > 0.15 * max(w_target, w_curr)`) et `> 1 %` absolu, ou si l'écart L1 global dépasse `15 %`.
  - **Contrôle quotidien de risque (tous les jours ouvrés) :** déclenchement immédiat (contournant le deadband) si la **Porte Ours Crypto** coupe une position crypto existante (`BTC < SMA200`), ou si la volatilité réalisée 20j du portefeuille dépasse `1,5 × target_vol` (`15 %` ann.) entraînant une réduction proportionnelle du risque.

### 2.4 Triple-Barrier Method & Meta-Labeling (López de Prado 2018)
- **Modèle primaire :** signal Carver (`forecast_i > 0`).
- **Étiquetage Triple-Barrière causal :** sur fenêtre croissante, pour chaque date passée `s` où `forecast > 0` :
  - Barrière haute : `+2,0 × ATR(20)[s]`
  - Barrière basse : `-2,0 × ATR(20)[s]`
  - Barrière verticale : **`20` séances de bourse**
  - Label `y = 1` si la barrière haute est touchée en premier (ou rendement positif à `s + 20` si aucune barrière horizontale n'est touchée), sinon `0`.
- **Purge stricte de 20 séances :** à toute date de décision `t`, seuls les échantillons `s <= t - 20` sont utilisés pour l'entraînement (garantissant que `s + 20 <= t` et zéro fuite d'information future).
- **Méta-modèle logistique L2 (`L2 = 25,0`, NumPy/SciPy L-BFGS-B, ré-entraînement mensuel causal)** sur **5 variables causales de régime** :
  1. Ratio de volatilité de l'actif `vol_20d / vol_60d`
  2. Corrélation moyenne inter-actifs (fenêtre glissante 60j)
  3. `^VIX` retardé (`VIX[t-1]` sur EU-UCITS et US-20Y pour homogénéité causale)
  4. Force de tendance Carver normalisée (`forecast / 20`)
  5. Drawdown de l'actif depuis son plus haut 126j (`Close / max_126 - 1`)
- **Dimensionnement de mise :** probabilité `p_success ∈ [0, 1]` → multiplicateur `m = clip((p_success - 0.35) / 0.35, 0.0, 1.0)` appliqué aux poids cibles de `CARVER_TREND_HRP` (reliquat balayé vers `SHV`/`XEON.DE`).

---

## 3. Quatre Stratégies Évaluées & Benchmarks (Frais & Capitaux)

### Stratégies actives (`N = 4` en V4.0 ; `N_cumul = 30` sur V2.7–V4.0)
1. **`ALLWEATHER_HRP_STATIC`** : HRP pur multi-actifs (sans filtre de tendance, rééquilibrage trimestriel avec deadband 10 %, crypto plafonnée `<= 10 %`).
2. **`CARVER_TREND_HRP`** : Carver EWMAC+Donchian + HRP + Vol Target 10 % + Position Inertia 15 % + Porte Ours Crypto + Cash rémunéré (`SHV`/`XEON.DE`).
3. **`CARVER_HRP_META`** : Ablation exacte ajoutant le **Triple-Barrier Meta-Labeling** (López de Prado 2018) au-dessus de `CARVER_TREND_HRP`.
4. **`TREND_EQUAL_RISK`** : Suivi de tendance multi-actifs par volatilité inverse (base Moskowitz-Ooi-Pedersen 2012 : tendance Carver > 0 pondérée par `1 / vol_60d` + Vol Target 10 % + Position Inertia 15 % + Porte Ours Crypto `<= 15 %` + Cash rémunéré).

### Benchmarks
- **US-20Y :** `SPY_BH`, `PORTFOLIO_60_40` (60 % SPY / 40 % IEF rééquilibré annuellement), `SHV_CASH`.
- **EU-UCITS :** `CW8_BH`, `PORTFOLIO_60_40_EUR` (60 % CW8.PA / 40 % XGLE.DE rééquilibré annuellement), `BTC_BH` (depuis 2018, sans dilution cash antérieure), `XEON_CASH` (`-0,10 %/an` TER).

### Profils de frais & capitaux (courtier multi-actifs fractionnaire)
- **Capitaux testés :** `100 €` et `1 000 €` (ordres fractionnaires `1e-6`, ordre minimum `1,00 €` afin d'autoriser la diversification sur 100 €).
- **Profils de coûts par côté :**
  1. `pro_015` (Base) : `0,10 %` commission + `0,05 %` demi-spread = **`0,15 % / côté`**, exécution `Open[t+1]`.
  2. `standard_030` (Standard) : **`0,30 % / côté`**, exécution `Open[t+1]`.
  3. `stress` (Stress ×2 + J+2) : **`0,30 % / côté`** + délai supplémentaire **`Open[t+2]`**.

---

## 4. Protocole de Validation Anti-Overfitting (CPCV/PBO, Bootstrap, Causalité & Verdict Honnête)

- **Découpage par régimes :**
  - **US-20Y :** `2008–2011` (GFC + Crise Euro), `2012–2019` (Cycle haussier), `2020–2026` (COVID + Krach 2022 + Bear Crypto 2026), et **Complet 19 ans (`2008–2026`)**.
  - **EU-UCITS :** `2011–2015` (Crise Euro), `2016–2021` (Expansion + COVID), `2022–2026` (Choc de taux 2022 + Bear Crypto 2026), et **Complet 16 ans (`2011–2026`)**.
- **CPCV & PBO (Bailey et al. 2014/2017) :** partitionnement en `S = 8` blocs contigus égaux → `C(8, 4) = 70` combinaisons IS/OOS avec **purge/embargo de 20 séances** à chaque frontière IS/OOS. Calcul exact du **PBO** (`P(rank_OOS(best_IS) < 0.5)`) et de la distribution des logits.
- **Batterie statistique complète :**
  - Bootstrap circulaire par blocs (`block = 20`, `5 000` tirages, graine `20261229`) contre **`60/40`** et contre **`CW8`/`SPY`** : excès CAGR + IC 95 %, Δ Sharpe, Δ MaxDD, Calmar, Sortino, Ulcer Index.
  - **Harvey-Liu-Zhu `t-stat`** (seuil `> 3,0`), **Holm-Bonferroni**, **White's Reality Check**, **Deflated Sharpe Ratio** (`N = 4` et `N_cumul = 30`), et **Minimum Track Record Length (`MinTRL`, Bailey & López de Prado 2012)** en années.
- **Porte de causalité automatisée (`causality_gate`) :**
  1. Perturber tous les prix et macro après `2022-06-30` DOIT produire une différence exacte **`0,0`** sur tous les poids HRP, prévisions Carver, probabilités Triple-Barrier Meta-Model et NAV `<= 2022-06-30`.
  2. Perturber `^VIX` du jour `t` DOIT produire une différence exacte **`0,0`** sur les sorties EU-UCITS du jour `t`.
- **Verdict scientifique honnête :** aucun feu vert argent réel (`GO`) n'est prononcé tant que TOUS les seuils durs ne sont pas validés simultanément (`PBO < 0,20`, `p_holm < 0,05`, `White RC p < 0,05`, `DSR(N=30) > 0,95`, `t-stat > 3,0`, survie au profil `stress ×2 + J+2`, ET période prospective live complétée).

---

## 5. Bot Paper Trading Live EU-UCITS, Cloud Quotidien & Interface `#v40`

- **Bot Paper Trading (`paper_v40.py`) :** suivi virtuel EU-UCITS EUR sur **100 €** et **1 000 €** depuis `2026-01-01` (puis incrémental en `--mode live` avec reprise de watermark après `ABSTENTION_HORLOGE` et contrôle NTP `horloge.py`) pour `CARVER_TREND_HRP` & `CARVER_HRP_META` vs `CW8_BH` & `PORTFOLIO_60_40_EUR`. Journal chaîné SHA-256 `PRIVE/paper_v40_ledger.jsonl`, état `paper_v40_state.json`, rapport quotidien `alerts/dernier_rapport_allweather_v40.md` + alerte optionnelle `notify_v28.py`.
- **Workflow Cloud (`cloud_workflows/quantlab_allweather_daily.yml`) :** Lun–Ven à `17:45 UTC` (`cron: '45 17 * * 1-5'`) + `workflow_dispatch`, `actions/checkout@v4` (`ref: main`), `collecte_v40.py`, `paper_v40.py --mode live`, `tests_v40.py`, `charts_v40.py`, `interface_v40.py`, `notify_v28.py`, `git pull --rebase origin main` avant `git push origin main`.
- **Tableau de bord hors ligne (`Interface/index.html#v40`) :** 17e onglet « All-Weather V4 », CSP `connect-src 'none'`, zéro régression sur les 16 vues existantes V1.8–V3.0.
