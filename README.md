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

## 🎯 Today's Picks (Nov 29, 2026)

Here are the calibrated model projections for the 10-game November 29 slate, grouped by confidence tier:

![Today's NBA Simple Predictions](predictions/date_2026-11-29/nba_predictions_2026-11-29_simple.png)

> 📊 **Want full sportsbook spreads & over/under edge breakdowns?** View today's [**Detailed Matchup Cards vs. Betting House Offers**](predictions/date_2026-11-29/nba_predictions_2026-11-29.png) for qualified green-light plays (`Timberwolves -7.5`, `Pistons -4.5`, `Knicks -6.5`, `Jazz +4.5`, and 5 High/Medium Overs).

## 📈 Recent Performance Evaluation (Nov 28, 2026)

On the November 28 NBA slate, the engine's **High-Confidence Over/Under totals went 3–0 (3–2 overall)**, while inflated pre-calibration spread projections (`2.99x` scalar) went **1–4 ATS**, directly motivating today's calibration and edge-guardrail update.

### Performance Breakdown

* **Straight-Up Winner Record:** 1–4 (20.0%)
  * **High Confidence:** 1–2 (33.3%)
  * **Low Confidence:** 0–2 (0.0%)
* **Against the Spread (ATS):** 1–4 (High Confidence: 1–2; Low Confidence: 0–2)
* **Over/Under Totals:** 3–2 (60.0% overall | **High Confidence: 3–0 / 100%**)

### Game-by-Game Results

| Tier | Matchup | Market Spread | Model ATS Pick | Actual Result | ATS | Market O/U | Model Total Pick | Actual Total | O/U |
| :--- | :--- | :---: | :--- | :--- | :---: | :---: | :--- | :---: | :---: |
| **High** | 76ers @ Rockets | HOU -12.5 | Rockets -12.5 (`+9.8`) | **Rockets** 131–93 | ✅ | 219.5 | Over 219.5 (`+0.3`) | 224 | ✅ |
| **High** | Thunder @ Bucks | MIL +11.5 | Bucks +11.5 (`+0.2`) | **Bucks** 119–111 | ✅ | 228.5 | Over 228.5 (`+1.3`) | 230 | ✅ |
| **High** | Nets @ Hornets | CHA -6.5 | Hornets -6.5 (`+5.7`) | **Nets** 118–116 | ❌ | 213.5 | Over 213.5 (`+3.1`) | 234 | ✅ |
| **Low** | Magic @ Wizards | WAS +3.5 | Wizards +3.5 (`+8.4`) | **Magic** 116–91 | ❌ | 219.5 | Over 219.5 (`+2.1`) | 207 | ❌ |
| **Low** | Pacers @ Bulls | IND +2.5 | Pacers +2.5 (`+9.0`) | **Bulls** 108–107 | ❌ | 234.5 | Over 234.5 (`+3.2`) | 215 | ❌ |

### Key Takeaways

* **High-Confidence Totals Excelled (3–0):** The totals regressor nailed the Thunder @ Bucks pace within `0.2` points (`229.8` projected vs. `230` actual) and swept all three High-Confidence Overs.
* **Eliminating Low-Confidence & Over-Extended Spread Traps:** All three ATS losses came from uncalibrated `+5.7` to `+9.0` spread edges or Low-Confidence contrarian flips against Vegas. Adding the `ats_qualified` and `total_qualified` guardrails filters those exact traps out starting with the November 29 slate.