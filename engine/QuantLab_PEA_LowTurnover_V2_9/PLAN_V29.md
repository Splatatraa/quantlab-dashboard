# Protocole pré-enregistré et gelé — QuantLab V2.9 (`QuantLab_PEA_LowTurnover_V2_9`)

**Date de gel préalable :** 29 décembre 2026 (avant toute collecte V2.9 et avant tout backtest V2.9)  
**Périmètre :** Étude scientifique 16 ans (2010–2026) PEA BoursoBank à faible rotation, avec fenêtre de crises historiques inédites (2011–2015), modèle ML de régime de volatilité/drawdown purgé, comparaison cash 0 % vs €STR (`XEON.DE` proxy de `CSH2.PA`), et moteur automatisé GitHub Actions Cloud.  
**Inmutabilité :** Aucun fichier des versions V1.7 à V2.8 n'est modifié. Une sauvegarde cryptographique SHA-256 complète de `Interface/` (V2.8) est figée dans `Interface_V28/` (`interface28.json`) avant toute mise à jour de l'interface.

---

## 1. Diagnostic structurel issu de V2.8 et règle anti-biais stricte

En V2.8 (fenêtre OOS 2020–2026 à 10 000 € BoursoMarkets), aucune stratégie active n'a battu `CW8_BH` (22 595 €, CAGR 12,16 %, Sharpe 0,80, Max DD 32,65 %) pour trois causes structurelles identifiées :
1. **Sur-rotation et frais de vente PEA (0,50 %)** : `ML_ENSEMBLE_WF` (387 ordres, 1 243 € de frais), `DM_VOL` (192 ordres, 1 119 €), `DM_TOP2` (131 ordres, 1 369 €).
2. **Coût d'opportunité du cash à 0 %** : ~40 % de trésorerie moyenne rémunérée à 0 % au lieu d'un fonds monétaire €STR éligible PEA (`CSH2.PA` / proxy historique `XEON.DE` moins 0,10 % TER).
3. **Exclusion de `CW8.PA` des portefeuilles actifs et prédiction bruyante de gagnants mensuels** : l'absence de cœur MSCI World combinée à une régression Ridge cross-sectionnelle sur les rendements mensuels bruts a généré du bruit et du churn.

### Règle anti-biais impérative (Post-V2.8 Semi-OOS vs Crises inédites)
- La période **`2020-01-02 → 2026-12-28`** ayant déjà été observée en V2.7/V2.8, elle est **explicitement étiquetée `Post-V2.8 Semi-OOS`** et ne sera JAMAIS présentée comme un holdout vierge.
- Pour obtenir une **fenêtre de validation historique véritablement inédite (jamais inspectée en V2.7 ni V2.8)**, l'historique est étendu jusqu'au **`2010-01-04`** (~4 340 séances Euronext, warmup 2010 = ~256 séances).
- **Quatre fenêtres d'évaluation fixes pré-enregistrées :**
  1. **Fenêtre 1 (`2011-01-03 → 2015-12-31`) — Crises inédites (5 ans)** : crise de la dette souveraine de la zone euro (2011) et choc Chine/Pétrole (2015). Jamais évaluée en V2.7/V2.8.
  2. **Fenêtre 2 (`2016-01-04 → 2019-12-31`) — Milieu d'échantillon (4 ans)**.
  3. **Fenêtre 3 (`2020-01-02 → 2026-12-28`) — Post-V2.8 Semi-OOS (7 ans)** : COVID-19, bear market inflationniste 2022, rallye 2023–2026.
  4. **Fenêtre complète (`2011-01-03 → 2026-12-28`) — Multi-régimes 16 ans (~4 080 séances Euronext)**.
- En complément, l'éligibilité dynamique des ETF lancés en 2013–2014 (`ESE.PA`, `PUST.PA`, `RS2K.PA`) est enregistrée et auditée sur `2015-01-02 → 2026-12-28` sans aucune fabrication de données manquantes ni biais de survivance.

---

## 2. Univers PEA, proxy €STR et alignement causal strict

- **ETF PEA long historique (depuis 2010) :** `CW8.PA` (MSCI World), `MSE.PA` (Euro Stoxx 50), `CAC.PA` (CAC 40), `JPN.PA` (MSCI Japan), `AEEM.PA` (MSCI Emerging Markets, lancé fin 2010 → éligible dynamiquement dès qu'au moins 252 séances réelles existent).
- **ETF PEA étendus (lancement 2013–2014) :** `ESE.PA` (S&P 500), `PUST.PA` (Nasdaq-100), `RS2K.PA` (Russell 2000) — éligibles dynamiquement dès qu'au moins **252 séances réelles** existent (jamais de backfill).
- **Poche défensive €STR :** `XEON.DE` (depuis `2010-01-04`), documenté explicitement comme **proxy historique** de l'ETF monétaire PEA `CSH2.PA` (Amundi EUR Overnight Return Swap UCITS ETF), auquel sont appliqués :
  - un **frais de gestion (TER) annuel explicite de 0,10 %** (déduit quotidiennement du prix ajusté `XEON.DE`),
  - les **mêmes frais de courtage BoursoBank, spread, parts entières, seuil 100 € et règlement T+2** lors de chaque achat/vente de la poche défensive.
- **Indicateurs macro gratuits (strictement décalés `< t`) :** `^VIX`, `^TNX`, `^IRX` (clôture NY 22h00 CET) et taux de change officiel BCE `eurofxref-hist.zip` (`USD/EUR`). Alignement strict `merge_asof(..., direction="backward", allow_exact_matches=False)` garantissant que toute valeur utilisée à la clôture Euronext `t` (17h30 CET) est strictement datée `<= t - 1`.

---

## 3. Contraintes réelles PEA BoursoBank et modes de trésorerie

- **Règles d'exécution :** Parts entières uniquement (`math.floor`), ordre minimum ETF `100 €`, `0 €` de frais de change, `0 %` de fiscalité interne PEA (dividendes crédités bruts en espèces), règlement-livraison Euronext `T+2`, zéro vente à découvert, zéro levier, dimensionnement causal sur `close[t-1]` exécuté à `open[t]` (coussin anti-gap 0,97).
- **Capitaux testés :** `1 000 €` et `10 000 €`.
- **Barèmes tarifaires :**
  - `bourso_markets` : 0,00 % achat, 0,50 % vente + 0,05 % spread/sens, délai J+1.
  - `pea_standard` : 0,50 % achat et vente + 0,05 % spread/sens, délai J+1.
  - `stress` : 1,00 % achat et vente + 0,10 % spread/sens, délai J+2.
- **Deux modes de trésorerie défensive testés systématiquement :**
  1. `cash_0pct` : trésorerie non investie rémunérée à `0 %`.
  2. `cash_estr` : trésorerie défensive placée sur `XEON.DE` (proxy `CSH2.PA`) moins 0,10 %/an TER, avec frais BoursoBank, parts entières, minimum 100 € et T+2 réels (les ventes de poche défensive financent les achats actions après T+2).

---

## 4. Cinq stratégies actives low-turnover pré-enregistrées (aucune optimisation sur OOS)

Tous les hyperparamètres ci-dessous sont figés économiquement **avant** toute exécution :

1. **`CW8_TREND_200`** : Filtre de tendance fin de mois sur `CW8.PA` vs SMA200 avec hystérésis : sortie vers défensif (cash ou €STR) si `CW8_adj < 0,97 * SMA200`, ré-entrée à 100 % `CW8.PA` si `CW8_adj > 1,01 * SMA200` (conservation de l'état courant dans la zone `[0,97 ; 1,01]`).
2. **`CW8_VOL_OVERLAY`** : Gestion de volatilité Moreira & Muir (2017) sur `CW8.PA` en fin de mois : volatilité estimée = moyenne `0,5 * vol_60 + 0,5 * vol_20` (annualisée), cible `18 %`, poids cible `w = clip(0,18 / vol_blend, 0,25, 1,00)`, avec **bande morte stricte de 15 %** (`|w_cible - w_courant| < 0,15` ⇒ aucun ordre).
3. **`CORE_SATELLITE_PEA`** : `70 %` Cœur `CW8.PA` (bande morte stricte `15 %` sur le poids du cœur) + `30 %` Satellite Tactique Dual-Momentum Top-1 parmi les ETF régionaux PEA éligibles (`>= 252` séances : `MSE/CAC/JPN/AEEM`, puis `ESE/PUST` dès éligibilité) si le momentum absolu `0,5 * (r_6M + r_12M) > 0` (avec hystérésis de maintien si rang `<= 2` et momentum `> 0`), sinon poche défensive cash/€STR.
4. **`RP_VOL_Q`** : Parité de risque inverse-volatilité **trimestrielle** (fins de mars, juin, septembre, décembre) sur les ETF actions PEA éligibles (`>= 252` séances : univers cœur 5 ETF `CW8/MSE/CAC/JPN/AEEM` + ETF régionaux éligibles), volatilité 60 séances, **bande morte de dérive de 10 %** (aucun trade si `max_i |w_cible_i - w_courant_i| < 0,10`).
5. **`ML_REGIME_WF`** : Régression logistique L2 régularisée à pondération de classes équilibrée (`class_weight='balanced'` pour corriger le déséquilibre naturel ~10 % de séances de crise, `scipy.optimize.minimize`, L-BFGS-B, `L2 = 25,0`, **purge/embargo strict de 21 séances de bourse** avant la date de décision `t`, minimum 120 observations d'entraînement) :
   - **Cible binaire de crise/drawdown :** `y_t = 1` si le rendement futur 21 séances de `CW8.PA` `< -4 %` **OU** la volatilité réalisée future 21 séances de `CW8.PA` `> 25 %` annualisée ; `0` sinon.
   - **8 variables causales strictes (`<= t`, macro US/BCE strictement `<= t-1`) :**
     1. Volatilité réalisée 20j de `CW8.PA`
     2. Volatilité réalisée 60j de `CW8.PA`
     3. Drawdown courant de `CW8.PA` depuis son plus haut 252j
     4. Distance relative de `CW8.PA` à sa SMA200 (`adj / SMA200 - 1`)
     5. `^VIX_{t-1}`
     6. Variation 20j de `^VIX_{t-1}` (`VIX_{t-1} / VIX_{t-21} - 1`)
     7. Pente des taux US `^TNX_{t-1} - ^IRX_{t-1}`
     8. Rendement 63j de `EUR/USD` (`USD_EUR_{t-1} / USD_EUR_{t-64} - 1`)
   - **Règle d'allocation déterministe :** `w_CW8 = clip(1,0 - 1,2 * max(0, p_stress - 0,25), 0,25, 1,0)`, avec **bande morte stricte de 20 %** (`|w_cible - w_courant| < 0,20` ⇒ aucun ordre).

### Témoins de comparaison
- **`CW8_BH`** : Achat-conservation 100 % `CW8.PA` (MSCI World PEA).
- **`EW_PEA_16Y`** : Équipondération rééquilibrée annuellement sur les ETF PEA éligibles (`>= 252` séances).
- **`CASH_EUR`** : 100 % espèces à 0 %.
- **`ESTR_BH`** : Achat-conservation 100 % `XEON.DE` (proxy `CSH2.PA`, moins 0,10 % TER annuel).

---

## 5. Protocole statistique anti-biais, porte de causalité et gouvernance Cloud

1. **Bootstrap circulaire par blocs** (`block = 20` séances, `5 000` tirages, graine `20261229`) face à `CW8_BH` sur les 4 fenêtres (`2011–2015`, `2016–2019`, `2020–2026`, `2011–2026`).
2. **Corrections de multiplicité :**
   - **Holm-Bonferroni** sur les `N = 5` stratégies actives V2.9.
   - **White's Reality Check (2000)** (p-valeur bootstrap max-t sur l'ensemble des 5 stratégies actives simultanément).
   - **Deflated Sharpe Ratio (Bailey & López de Prado 2014)** calculé pour **`N = 5`** (V2.9) **ET** en cumulé sur l'ensemble des versions QuantLab V2.7 + V2.8 + V2.9 (**`N_cumul = 20`** : 10 stratégies V2.7 + 5 stratégies V2.8 + 5 stratégies V2.9).
3. **Porte de causalité automatisée (tolérance exacte `0,0`) :**
   - Perturber toutes les données après le `2021-06-30` doit produire une différence strictement nulle (`0,0`) sur tous les poids, probabilités `p_stress`, signaux et NAV de `ML_REGIME_WF` pour toute date `<= 2021-06-30`.
   - Perturber les séries macro US du jour `t` doit produire une différence strictement nulle (`0,0`) sur les features et signaux Euronext du jour `t`.
4. **Critères stricts de verdict honnête :**
   - Une stratégie ne peut recevoir le verdict `VALIDÉE` pour argent réel que si elle satisfait **simultanément** : `p_holm < 0,05`, `White RC p < 0,05`, `DSR(N_cumul=20) > 0,95`, borne basse IC 95 % excès vs `CW8_BH > 0`, survie au scénario `stress` (×2 + J+2), **ET** validation prospective live à partir du `2026-12-29` (puisque `2020–2026` est Post-V2.8 Semi-OOS).
   - À défaut, le verdict est **`INCONCLUSIF — NO-GO ARGENT RÉEL`** (même si la réduction de drawdown ou de rotation est encourageante en paper trading).
5. **Gouvernance Cloud (`AUTO_PROMOTE_LIVE = False`) :**
   - Zéro ordre réel, zéro clé BoursoBank, zéro scraping.
   - Les runs nocturnes Cloud (2 000 trajectoires Monte Carlo, diagnostics de sensibilité, contrôle de causalité) sont journalisés en chaîne SHA-256 (`PRIVE/overnight_runs_v29.jsonl`) et ne modifient jamais automatiquement les paramètres de paper trading.
