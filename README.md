# NBA Predictive Engine 🏀

Welcome to the **NBA Predictive Engine**, a data-driven modeling tool designed to project straight-up winners, point spreads, and over/under totals for daily NBA matchups in local Mountain Time (MT).

## 🎯 Today's Featured Pick — Tuesday, Dec 1, 2026 (6:30 PM MT)

### Toronto Raptors @ Houston Rockets — Toyota Center (Houston, TX)
* **Winner Pick:** **Houston Rockets**
* **Model Blend:** **58.9%** (vs. **50.0%** Vegas baseline)
* **Projected Margin & Score:** **Rockets +9.7** (**Rockets 117.4 – Raptors 107.7**)
* **Projected Total:** **225.1** points
* **Confidence Tier:** **Medium Confidence** *(highest-conviction pick on the Dec 1 slate)*

### Why the Model Likes Houston
1. **Home-Court Dominance & Roster Core:** Houston protects home court at Toyota Center backed by Alperen Şengün, Kevin Durant, Jabari Smith Jr., and Amen Thompson, giving the Rockets superior halfcourt shot-making and frontcourt physicality.
2. **Raptors Injury Hit:** Toronto enters without key wings **Kawhi Leonard** (knee) and **RJ Barrett** (hamstring), reducing the Raptors' perimeter creation and secondary scoring against Houston's defensive length.
3. **Model vs. Fatigue Watch:** While Houston is playing on short turnaround after Monday night's 110–105 win over the Lakers—which warrants watching live spread movement around `-7.5`—our calibrated blend still favors Houston outright with a `+9.7` projected margin.

![Today's NBA Simple Predictions](predictions/date_2026-12-01/nba_predictions_2026-12-01_simple.png)

### Today's Full Slate Overview (Dec 1, 2026 — All Times MT)

| Tier | Matchup (Away @ Home) | Tip-Off (MT) | Model Blend | Winner Pick | Margin | Proj. Score (Home – Away) | Proj. Total |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **Medium** | **Raptors @ Rockets** | 6:30 PM | **58.9%** | **Rockets** | **+9.7** | 117.4 – 107.7 | 225.1 |
| **Low / Toss-Up** | **Pacers @ Cavaliers** | 5:00 PM | 53.7% | **Cavaliers** | +5.0 | 117.5 – 112.5 | 230.0 |
| **Low / Toss-Up** | **Grizzlies @ 76ers** | 5:00 PM | 51.5% | **76ers** | +3.2 | 115.3 – 112.1 | 227.5 |
| **Low / Toss-Up** | **Hawks @ Heat** | 5:30 PM | 50.2% | **Hawks** | +1.7 | 118.5 – 116.7 | 235.2 |
| **Low / Toss-Up** | **Knicks @ Bulls** | 6:00 PM | 59.9% | **Knicks** | +6.8 | 113.5 – 120.3 | 233.8 |
| **Low / Toss-Up** | **Clippers @ Suns** | 7:00 PM | 50.9% | **Suns** | +2.7 | 114.1 – 111.4 | 225.5 |
| **Low / Toss-Up** | **Jazz @ Warriors** | 8:00 PM | 57.6% | **Warriors** | +8.5 | 120.4 – 111.9 | 232.4 |
| **Low / Toss-Up** | **Timberwolves @ Trail Blazers** | 9:00 PM | 55.6% | **Timberwolves** | +2.9 | 111.8 – 114.7 | 226.5 |

> 📊 **Want full sportsbook spreads & over/under edge breakdowns?** Run `src/render_nba_prediction_table.py` after tip-off odds finalize to view [**Detailed Matchup Cards vs. Betting House Offers**](predictions/date_2026-12-01/nba_predictions_2026-12-01.png).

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