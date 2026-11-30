# NBA Predictive Engine 🏀

Welcome to the **NBA Predictive Engine**, a data-driven modeling tool designed to project straight-up winners, point spreads, and over/under totals for daily NBA matchups.

## 🚀 Pipeline Enhancements (Latest Update)

To continually minimize margin of error and prevent over-extended spread projections against sharp sportsbook lines, the engine recently underwent four major upgrades:

* **MAE-Optimal Margin Scaling & Platt Probability Calibration:** Replaced raw standard-deviation stretching (`2.99x`) with an out-of-sample MAE-minimizing scalar (`1.00x`–`1.85x`) paired with 1D Logistic Regression (Platt scaling) and a 65/35 market-implied blend so win probabilities remain grounded.
* **Market Edge Guardrails (`ats_qualified` & `total_qualified`):** Automatically filters green-light betting highlights to **High** and **Moderate** market-aligned tiers within calibrated edge windows (`0.3`–`6.0` pts on spreads, `1.5`–`18.0` pts on totals), rendering Low-Confidence or over-extended leans in neutral slate gray.
* **Automated Hyperparameter Tuning (Optuna):** Runs chronological Optuna studies (`reg:absoluteerror` with L1/L2 regularization) to select optimal tree depth, learning rate, and estimators without holdout leakage.
* **Advanced Schedule Density Tracking:** Captures cumulative situational fatigue via back-to-back (`is_b2b`) and 3-games-in-4-nights (`is_3_in_4`) indicators alongside rolling efficiency metrics.

## 🛠️ Getting Started

Follow these steps to set up the engine and generate your own daily predictions.

### Prerequisites

Ensure you have Python 3.8+ installed. It is recommended to use a virtual environment.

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

## 🎯 Tomorrow's Slate & Projections (Nov 30, 2026)

Here is the 7-game Monday, November 30 NBA slate with early market consensus, fatigue flags (`is_b2b`), and calibrated model leans (run `07_predict_nba_slate.py` once morning lines settle to lock in final `ats_qualified` and `total_qualified` triggers):

![Tomorrow's NBA Simple Predictions](predictions/date_2026-11-30/nba_predictions_2026-11-30_simple.png)

| Tier | Matchup (Away @ Home) | Tip-Off (MT) | Fatigue Flag | Early Market Line | Model Lean | Key Edge / Notes |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- |
| **High** | **Thunder @ Nets** | 5:30 PM | Rested | OKC -8.5 \| O/U 225.5 | **Thunder** (~81% Win) | Strongest talent gap on the board (`OKC 10-10` vs. `BKN 5-14`). |
| **High** | **Spurs @ Bucks** | 6:00 PM | **SAS B2B** | Market Pending | **Spurs** (ATS Caution) | `SAS (16-4)` on 2nd night of B2B vs. `MIL (2-18)`; `is_b2b` tempers margin. |
| **Moderate** | **Nuggets @ Pistons** | 5:00 PM | **Both B2B** | DET -1.5 \| O/U 216.5 | **Pistons -1.5** | Both teams played Nov 29; Detroit holds home-court edge (`52.6%`–`67.6%`). |
| **Moderate** | **Lakers @ Rockets** | 5:30 PM | **LAL B2B** | HOU -4.5 (Consensus) | **Rockets** | `LAL (16-4)` on road B2B after Memphis; `HOU (15-5)` rested at home. |
| **Moderate** | **Pelicans @ Kings** | 8:00 PM | **Both B2B** | Market Pending | **Pelicans** | Both teams traveling/playing on zero rest; lean Under on B2B legs. |
| **Low** | **Wizards @ Hornets** | 5:00 PM | Rested | CHA -2.5 | **Hornets -2.5** | Close coin-flip projection; avoid over-extended spread exposure. |
| **Low** | **Celtics @ Mavericks** | 6:00 PM | **BOS B2B** | DAL ~-1.5 to +1.5 | **Mavericks** (Fade BOS B2B) | `BOS (12-8)` on road B2B after loss in SA; `DAL (12-7)` 7–3 in last 10. |

> 📊 **Want full sportsbook spreads & over/under edge breakdowns?** Run `src/render_nba_prediction_table.py` after tip-off odds finalize to view [**Detailed Matchup Cards vs. Betting House Offers**](predictions/date_2026-11-30/nba_predictions_2026-11-30.png).

### Pipeline Notes for Nov 30 Run

* **Heavy Back-to-Back Slate:** Five of tomorrow's seven games involve at least one team on the second night of a back-to-back (`DEN`, `DET`, `LAL`, `BOS`, `SAS`, `NOP`, `SAC`). Ensure `01_nba_data_ingestion.py` and `02_nba_feature_engineering.py` ingest Nov 29 final scores before running `07_predict_nba_slate.py` so `is_b2b` flags update accurately.
* **Top Qualified Plays to Watch:** Once morning sportsbook lines post for **Spurs @ Bucks** and **Pelicans @ Kings**, **Thunder @ Nets** (`OKC -8.5`) and **Lakers @ Rockets** (resting `HOU` vs. tired `LAL`) project as the cleanest `ats_qualified` candidates.

## 📈 Recent Performance Evaluation (Nov 29, 2026)

On the 10-game November 29 slate, the engine went **3–7 (30.0%)** straight-up. While its lone **High-Confidence** selection hit comfortably, widespread road upsets across the Moderate and Low tiers—plus a league-wide scoring dip—weighed on overall accuracy.

### Performance Breakdown

* **Straight-Up Winner Record:** 3–7 (30.0%)
  * **High Confidence:** 1–0 (100.0%)
  * **Moderate Confidence:** 1–3 (25.0%)
  * **Low Confidence / Toss-Up:** 1–4 (20.0%)
* **Over/Under Totals:** 3–7 vs. Model Projections (7 of 10 games finished Under the engine's projected total)

### Game-by-Game Results

| Tier | Matchup | Model Pick (Proj. Margin) | Actual Result | SU | Proj. Total | Actual Total | O/U vs. Model |
| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **High** | Timberwolves @ Kings | **Timberwolves** (`+8.3`) | **Timberwolves** 116–98 | ✅ | 238.1 | 214 | Under (`-24.1`) |
| **Moderate** | Suns @ Jazz | **Suns** (`+2.2`) | **Jazz** 112–105 | ❌ | 235.0 | 217 | Under (`-18.0`) |
| **Moderate** | Magic @ Pistons | **Pistons** (`+9.3`) | **Magic** 108–101 | ❌ | 213.3 | 209 | Under (`-4.3`) |
| **Moderate** | Hawks @ Knicks | **Knicks** (`+8.9`) | **Hawks** 132–108 | ❌ | 221.9 | 240 | Over (`+18.1`) |
| **Moderate** | Pelicans @ Trail Blazers | **Trail Blazers** (`+0.6`) | **Trail Blazers** 112–109 | ✅ | 232.9 | 221 | Under (`-11.9`) |
| **Low** | Heat @ Cavaliers | **Cavaliers** (`+6.1`) | **Heat** 124–119 | ❌ | 240.8 | 243 | Over (`+2.2`) |
| **Low** | Lakers @ Grizzlies | **Grizzlies** (`+6.6`) | **Lakers** 103–95 | ❌ | 231.1 | 198 | Under (`-33.1`) |
| **Low** | Celtics @ Spurs | **Celtics** (`+2.8`) | **Spurs** 126–105 | ❌ | 222.2 | 231 | Over (`+8.8`) |
| **Low** | Nuggets @ Raptors | **Nuggets** (`+1.0`) | **Raptors** 118–105 | ❌ | 227.9 | 223 | Under (`-4.9`) |
| **Low** | Clippers @ Warriors | **Warriors** (`+5.8`) | **Warriors** 105–103 | ✅ | 224.5 | 208 | Under (`-16.5`) |

### Key Takeaways

* **High-Confidence Isolation Worked (1–0):** The engine's only High-Confidence play—**Timberwolves (`+8.3`)**—won by 18 points, validating the stricter top-tier threshold.
* **Vegas Disagreements Remained Costly (0–3):** In the three Low-Confidence games where the model flipped against Vegas's implied favorite (`Cavaliers` 48.9%, `Grizzlies` 39.8%, `Celtics` 36.1%), Vegas swept **3–0** while the model went **0–3**.
* **Over-Extended Moderate Margins & Totals Drift:** Projected heavy home favorites in Detroit (`+9.3`) and New York (`+8.9`) both lost outright—reinforcing the `6.0`-point max spread edge guardrail—while 7 of 10 games finished Under model totals.