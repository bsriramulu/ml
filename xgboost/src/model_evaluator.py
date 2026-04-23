# =============================================
# src/model_evaluator.py  (FIXED VERSION)
#
# CHANGES SUMMARY:
# 1. Replaced all emoji characters with plain
#    ASCII text alternatives throughout the file
#    (Root cause: Windows cp1252 codec cannot
#    encode emoji like trophy, checkmark, warning)
#
# 2. Added encoding='utf-8' to open() call when
#    writing the report file to disk
#
# 3. Added encoding='utf-8' to logger file handler
#    in logger_setup.py (see Fix 2 below)
# =============================================

import numpy as np
import pandas as pd
import logging
import os

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

logger = logging.getLogger(__name__)


class ModelEvaluator:
    """
    Calculates and reports model performance metrics.

    Attributes
    ----------
    config  : dict - Evaluation config from config.yaml
    metrics : dict - Stores computed metric values
    """

    def __init__(self, config: dict):
        """
        Parameters
        ----------
        config : dict - The 'evaluation' section from config.yaml
        """
        self.config  = config
        self.metrics = {}

        logger.info("ModelEvaluator initialized.")

    def compute_metrics(
        self,
        y_actual: pd.Series,
        y_predicted: np.ndarray
    ) -> dict:
        """
        Calculates all performance metrics and stores them.

        Parameters
        ----------
        y_actual    : pd.Series  - True house prices
        y_predicted : np.ndarray - XGBoost predicted prices

        Returns
        -------
        dict - All computed metrics
        """
        logger.info("Computing evaluation metrics...")

        # RMSE: Root Mean Squared Error
        # Same units as price ($), penalizes large errors heavily
        rmse = np.sqrt(mean_squared_error(y_actual, y_predicted))

        # MAE: Mean Absolute Error
        # "On average, we are off by $X"
        mae = mean_absolute_error(y_actual, y_predicted)

        # R2: Coefficient of Determination
        # 1.0 = perfect fit, 0.0 = no better than predicting mean
        r2 = r2_score(y_actual, y_predicted)

        # MAPE: Mean Absolute Percentage Error
        # "On average, our prediction is X% off"
        mape = np.mean(
            np.abs((y_actual - y_predicted) / y_actual)
        ) * 100

        self.metrics = {
            'RMSE': rmse,
            'MAE' : mae,
            'R2'  : r2,
            'MAPE': mape
        }

        logger.info(
            f"Metrics | RMSE: ${rmse:,.2f} | "
            f"MAE: ${mae:,.2f} | "
            f"R2: {r2:.4f} | "
            f"MAPE: {mape:.2f}%"
        )

        return self.metrics

    def grade_model(self) -> str:
        """
        Assigns a performance grade based on R2 score.

        FIX: Replaced emoji characters (trophy, checkmark, warning)
             with plain ASCII text that Windows cp1252 can handle.

        Returns
        -------
        str - Performance grade label (plain text, no emoji)
        """
        r2         = self.metrics.get('R2', 0)
        thresholds = self.config['r2_thresholds']

        # ---------------------------------------------------
        # BEFORE (caused UnicodeEncodeError on Windows):
        #   "🏆 EXCELLENT (R2 > 0.90)"
        #   "✅ GOOD (R2 > 0.75)"
        #   "⚠️  NEEDS IMPROVEMENT (R2 < 0.75)"
        #
        # AFTER (plain ASCII, works on all platforms):
        #   "[EXCELLENT] R2 > 0.90"
        #   "[GOOD]      R2 > 0.75"
        #   "[POOR]      R2 < 0.75 - Needs Improvement"
        # ---------------------------------------------------

        if r2 >= thresholds['excellent']:
            grade = "[EXCELLENT] R2 > 0.90 - Model performs very well!"
        elif r2 >= thresholds['good']:
            grade = "[GOOD]      R2 > 0.75 - Model is performing well!"
        else:
            grade = "[POOR]      R2 < 0.75 - Model needs improvement!"

        # This logger.info() call was the first point of failure.
        # Now it only contains plain ASCII characters.
        logger.info(f"Model Grade: {grade}")

        return grade

    def generate_report(
        self,
        y_actual: pd.Series,
        y_predicted: np.ndarray,
        filepath: str
    ) -> None:
        """
        Generates a human-readable performance report and saves it.

        FIX 1: Removed all emoji from report string
        FIX 2: Added encoding='utf-8' to open() so the file
               writer uses UTF-8 instead of the Windows default
               cp1252 codec (which rejects non-ASCII characters)

        Parameters
        ----------
        y_actual    : pd.Series  - True house prices
        y_predicted : np.ndarray - Predicted house prices
        filepath    : str        - Where to save the report
        """
        # Build the comparison table for the first 10 houses
        comparison_df = pd.DataFrame({
            'Actual Price ($)'   : y_actual.values,
            'Predicted Price ($)': y_predicted,
            'Error ($)'          : y_actual.values - y_predicted,
            'Error (%)'          : (
                (y_actual.values - y_predicted) / y_actual.values * 100
            )
        })

        grade = self.grade_model()

        # ---------------------------------------------------
        # FIX: Plain ASCII report string only
        # No emoji = no UnicodeEncodeError on any platform
        # ---------------------------------------------------
        report = f"""
{'=' * 60}
     XGBOOST HOUSE PRICE MODEL - PERFORMANCE REPORT
{'=' * 60}

PERFORMANCE GRADE:
  {grade}

METRICS SUMMARY:
----------------
  Root Mean Squared Error (RMSE) : ${self.metrics['RMSE']:>12,.2f}
  Mean Absolute Error     (MAE)  : ${self.metrics['MAE']:>12,.2f}
  R-Squared               (R2)   : {self.metrics['R2']:>12.4f}  ({self.metrics['R2']*100:.2f}%)
  Mean Abs Percent Error  (MAPE) : {self.metrics['MAPE']:>12.2f}%

INTERPRETATION:
---------------
  - On average, predictions are off by : ${self.metrics['MAE']:,.2f}
  - The model explains                  : {self.metrics['R2']*100:.2f}% of price variation
  - Average percentage error            : {self.metrics['MAPE']:.2f}%

PREDICTION SAMPLE (First 10 Houses):
--------------------------------------
{comparison_df.head(10).to_string(index=False)}

{'=' * 60}
Generated by: XGBoost House Price Predictor v1.0.0
{'=' * 60}
"""
        # Ensure the output directory exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # ---------------------------------------------------
        # FIX: Added encoding='utf-8' to open()
        #
        # BEFORE (caused UnicodeEncodeError):
        #   with open(filepath, 'w') as f:
        #
        # AFTER (explicitly sets UTF-8 encoding):
        #   with open(filepath, 'w', encoding='utf-8') as f:
        #
        # Without specifying encoding, Python uses the system
        # default (cp1252 on Windows), which cannot encode
        # many Unicode characters including common symbols.
        # Always specify encoding='utf-8' for text file writes!
        # ---------------------------------------------------
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)

        # Print to console (plain ASCII only)
        print(report)
        logger.info(f"Performance report saved to: {filepath}")
