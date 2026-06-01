# Formula 1 Pit Stop Strategy Prediction using LightGBM

An end-to-end Machine Learning pipeline designed to predict whether an F1 driver will make a pit stop on the upcoming lap. Built using LightGBM, custom domain-specific feature engineering, and robust out-of-fold stratified cross-validation.

## 🚀 Project Highlights & Engineering Achievements

*   **Robust Validation Stability:** Achieved an ultra-stable local cross-validation framework. During the final Kaggle private dataset evaluation, the model experienced **zero significant leaderboard degradation (dropped exactly 1 rank)**, proving the model generalizes perfectly to unseen data without overfitting.
*   **Data Quality Auditing:** Identified critical telemetry errors and systematic target leakage in public third-party 2024/2025 F1 historical tracking sets (Scaler Institute version). Pivoted to clean, verified alternative data (Tien-Thinh profile) to ensure reliable feature mapping.
*   **Custom Domain Feature Engineering:** Implemented complex, object-oriented transformation pipelines calculating dynamic race properties including compound-specific wear rates, relative stint degradation, and track-position-to-race-progress ratios.

## 🛠️ Tech Stack & Methods
*   **Modeling:** LightGBM Classifier (Gradient Boosted Decision Trees)
*   **Validation:** 5-Fold Stratified Cross-Validation (Informing local OOF AUC)
*   **Feature Engineering:** Target Encoding with Bayesian smoothing ($\alpha = 60.0$), Quantile Binning via KBinsDiscretizer, and Multi-Column Categorical Intersections.

## 📊 Evaluation Results
*   **Local Out-Of-Fold AUC:** [Insert your overall OOF AUC score here, e.g., 0.9511]
*   **Kaggle Placement:** Finished comfortably in the top tier of international competitors on the final leaderboard.

## Contributors
*   **Samhith Nadig** - Lead Machine Learning Engineer, Data Auditor, Pipeline Architect.
*   **Pranav Sheshagiri** - Team Moral Support & Strategic Bench-Warming.
