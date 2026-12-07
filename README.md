# NBA Predictive Engine 🏀

Welcome to the **NBA Predictive Engine**, a data-driven modeling tool designed to project straight-up winners, point spreads, and over/under totals for daily NBA matchups in local Mountain Time (MT).

## 🎯 Today's Featured Pick — Monday, Dec 7, 2026 (5:30 PM MST)

### Charlotte Hornets @ Toronto Raptors — Scotiabank Arena (Toronto, ON)

* **Winner Pick:** **Toronto Raptors**
* **Model Blend:** **61.9%** (vs. **67.4%** Vegas implied)
* **Projected Margin & Score:** **Raptors +6.9** (**Raptors 111.5 – Hornets 104.6**)
* **Projected Total:** **216.2** points
* **Confidence Tier:** **Medium Confidence** *(sole Medium-Confidence play on the Dec 7 slate)*

### Why Toronto Is the Top Pick Today

1. **Strongest Model & Market Alignment:** The Raptors are the only Medium-Confidence selection on tonight's board, projecting a `+6.9` home margin (`111.5–104.6`) with a `61.9%` model blend while the remaining three games sit in low-confidence/toss-up territory.
2. **Charlotte Road & Injury Disadvantage:** Charlotte enters on an eight-game road losing streak with Kon Knueppel ruled out (hamstring) and starting guard Coby White questionable (back), limiting perimeter spacing and secondary shot creation.
3. **Home Star Core:** Scottie Barnes and Immanuel Quickley give Toronto a steadier halfcourt offensive anchor at Scotiabank Arena than a depleted Hornets backcourt.

![Today's NBA Simple Predictions](predictions/date_2026-12-07/nba_predictions_2026-12-07_simple.png)

### Today's Full Slate Overview (Dec 7, 2026 — All Times MST)

| Tier | Matchup (Away @ Home) | Tip-Off (MST) | Model Blend | Winner Pick | Margin | Proj. Score (Home – Away) | Proj. Total |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Medium** | **Hornets @ Raptors** | 5:30 PM | **61.9%** | **Raptors** | **+6.9** | 111.5 – 104.6 | 216.2 |
| **Low / Toss-Up** | **Heat @ Pacers** | 5:00 PM | 52.5% | **Pacers** | +1.1 | 119.2 – 118.1 | 237.4 |
| **Low / Toss-Up** | **Nets @ Bulls** | 6:00 PM | 54.6% | **Bulls** | +4.4 | 121.4 – 117.0 | 238.4 |
| **Low / Toss-Up** | **Warriors @ Pelicans** | 6:00 PM | 57.3% | **Warriors** | +2.2 | 116.2 – 118.4 | 234.6 |

> 📊 **Want full sportsbook spreads & over/under edge breakdowns?** Run `src/render_nba_prediction_table.py` after tip-off odds finalize to view [**Detailed Matchup Cards vs. Betting House Offers**](predictions/date_2026-12-07/nba_predictions_2026-12-07.png).

---

## 🎰 Best Parlay Pick & Breakdown (Dec 7, 2026)

### Recommended 3-Leg Moneyline Parlay: **Raptors ML + Bulls ML + Pacers ML**

1. **Toronto Raptors ML (vs. Charlotte Hornets — 5:30 PM MST):**
   * **Why It's in the Parlay:** Highest-conviction straight-up side on the slate (`61.9%` model blend, `+6.9` margin), backed by home court at Scotiabank Arena, Charlotte's eight-game road skid, and injuries to Knueppel and White.
2. **Chicago Bulls ML (vs. Brooklyn Nets — 6:00 PM MST):**
   * **Why It's in the Parlay:** Projected `+4.4` home win (`54.6%` model blend) at United Center, building on Chicago's 137–107 season-series win over Brooklyn and home-court advantage.
3. **Indiana Pacers ML (vs. Miami Heat — 5:00 PM MST):**
   * **Why It's in the Parlay:** With **Giannis Antetokounmpo ruled out** (left toe soreness), Miami loses its primary MVP-caliber creator and interior force on the road at Gainbridge Fieldhouse, tilting a tight home toss-up (`+1.1` model margin, `52.5%` blend) toward Indiana.

* **Why Skip Warriors ML in the Parlay:** Although the local model leans **Warriors +2.2** (`57.3%` blend), Golden State carries a heavy injury list (Jimmy Butler III, Kristaps Porziņģis, Moses Moody, and Gary Payton II out; Stephen Curry managing an oblique) on the road in New Orleans—making **Pelicans +3.5** a safer spread angle than anchoring a parlay leg on a shorthanded road favorite.

---

## 🚀 Pipeline Enhancements

* **MAE-Optimal Margin Scaling & Platt Probability Calibration:** Replaced raw standard-deviation stretching (`2.99x`) with an out-of-sample MAE-minimizing scalar (`1.00x`–`1.85x`) paired with 1D Logistic Regression (Platt scaling) and a calibrated model/market blend so win probabilities remain grounded.
* **Market Edge Guardrails (`ats_qualified` & `total_qualified`):** Filters green-light betting highlights to **High** and **Moderate** market-aligned tiers within calibrated edge windows (`0.3`–`6.0` pts on spreads, `1.5`–`18.0` pts on totals), keeping Low-Confidence or toss-up games in neutral slate gray.
* **Automated Hyperparameter Tuning (Optuna):** Runs chronological Optuna studies (`reg:absoluteerror` with L1/L2 regularization) to select optimal tree depth, learning rate, and estimators without holdout leakage.
* **Advanced Schedule Density Tracking:** Captures cumulative situational fatigue via back-to-back (`is_b2b`) and 3-games-in-4-nights (`is_3_in_4`) indicators alongside rolling efficiency metrics.

## 🛠️ Getting Started

### Prerequisites

Ensure you have Python 3.8+ installed using a virtual environment.

### Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/yourusername/nba-predictive-engine.git
   cd nba-predictive-engine
   ```

2. Install the required dependencies:

   ```bash
   pip install pandas numpy xgboost scikit-learn scipy requests python-dotenv optuna nba_api matplotlib pillow
   ```

### Usage

Run the pipeline in chronological order:

```bash
# 1. Fetch historical games
python src/01_nba_data_ingestion.py

# 2. Engineer features (Rolling EMAs & Fatigue)
python src/02_nba_feature_engineering.py

# 3. Optimize and train XGBoost models with Platt calibration
python src/03_nba_model_training.py

# 4. Generate today's predictions & market edge qualifications
python src/07_predict_nba_slate.py

# 5. Render the simple summary table and detailed sportsbook cards
python src/render_nba_prediction_table.py
```

## 📈 Recent Performance Evaluation (Nov 30, 2026)

On the 7-game Monday, November 30 slate, the model went **2–5 straight-up** (**Thunder** 109–101 over Nets and **Rockets** 110–105 over Lakers) and **3–4 on Over/Under totals**, reinforcing the value of isolating higher-conviction spots rather than forcing action on coin-flip matchups.