# XGBoost House Price Predictor 🏡

A complete, production-style Machine Learning project demonstrating 
XGBoost Gradient Boosting for house price prediction.

Built as part of an undergraduate ML course to demonstrate:
- Gradient Descent and Boosting concepts
- Clean, modular Python project structure
- Professional software engineering practices

---

## Project Structure

xgboost_house_price/
├── config/config.yaml       # All settings in one place
├── src/                     # Core Python modules
├── tests/                   # Unit tests
├── outputs/                 # Auto-generated plots and reports
├── models/saved/            # Trained model files
├── logs/                    # Runtime logs
└── main.py                  # Run this to execute everything

---

## Quick Start

### 1. Clone/Download the Project
cd xgboost_house_price

### 2. Create a Virtual Environment
python -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows

### 3. Install Dependencies
pip install -r requirements.txt

### 4. Run the Full Pipeline
python main.py

### 5. Run Tests
pytest tests/ -v

---

## Output Files Generated

| File | Description |
|------|-------------|
| data/raw/house_data_raw.csv | Raw generated dataset |
| data/processed/house_data_processed.csv | Encoded dataset |
| models/saved/xgboost_house_model.json | Trained model |
| outputs/plots/feature_importance.png | Feature importance chart |
| outputs/plots/learning_curve.png | Error descent chart |
| outputs/plots/prediction_vs_actual.png | Prediction accuracy chart |
| outputs/plots/residuals.png | Residual analysis chart |
| outputs/reports/model_performance.txt | Full metrics report |
| logs/training.log | Complete runtime log |

---

## Key Concepts Demonstrated

| Concept | Where in Code |
|---------|---------------|
| Gradient/Residuals | model_trainer.py → fit() |
| Boosting Loop | n_estimators in config.yaml |
| Learning Rate | learning_rate in config.yaml |
| Regularization | reg_alpha, reg_lambda in config.yaml |
| Feature Importance | visualizer.py → plot_feature_importance() |
| Train/Test Split | data_preprocessor.py → split_train_test() |
