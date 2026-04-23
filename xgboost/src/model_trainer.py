# =============================================
# src/model_trainer.py  (FIXED VERSION)
#
# CHANGE SUMMARY:
# - save_model() now uses joblib instead of
#   xgboost's native save_model() to avoid the
#   _estimator_type compatibility error
# - load_model() updated to match joblib loading
# - Added a fallback strategy with clear comments
# =============================================

import xgboost as xgb
import pandas as pd
import numpy as np
import logging
import os
import yaml
import joblib                          # <-- NEW IMPORT added here
from datetime import datetime

logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Manages the full lifecycle of XGBoost model training.

    Attributes
    ----------
    config      : dict          - Model config from config.yaml
    model       : XGBRegressor  - The XGBoost model instance
    evals_result: dict          - Training/test error per round
    """

    def __init__(self, config: dict):
        """
        Parameters
        ----------
        config : dict - The 'model' section from config.yaml
        """
        self.config       = config
        self.model        = None
        self.evals_result = {}

        logger.info("ModelTrainer initialized.")

    def build(self) -> None:
        """
        Instantiates the XGBRegressor with parameters from config.yaml.
        """
        params = self.config['params']

        logger.info("Building XGBoost model with parameters:")
        for key, value in params.items():
            logger.info(f"  {key:<20}: {value}")

        # **params unpacks the dictionary as keyword arguments
        self.model = xgb.XGBRegressor(**params)

        logger.info("XGBoost model built successfully.")

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_test:  pd.DataFrame,
        y_test:  pd.Series
    ) -> None:
        """
        Trains the XGBoost model using gradient boosting.

        Parameters
        ----------
        X_train : pd.DataFrame - Training features
        y_train : pd.Series    - Training target prices
        X_test  : pd.DataFrame - Test features
        y_test  : pd.Series    - Test target prices
        """
        if self.model is None:
            raise RuntimeError("Model not built yet. Call build() first.")

        verbose    = self.config['training']['verbose']
        start_time = datetime.now()

        logger.info("=" * 60)
        logger.info("STARTING XGBOOST TRAINING")
        logger.info(f"Training on   {len(X_train)} houses | "
                    f"Validating on {len(X_test)} houses")
        logger.info("=" * 60)

        self.model.fit(
            X_train,
            y_train,
            eval_set=[(X_train, y_train), (X_test, y_test)],
            verbose=verbose
        )

        self.evals_result = self.model.evals_result()
        duration          = (datetime.now() - start_time).total_seconds()

        logger.info("=" * 60)
        logger.info(f"TRAINING COMPLETE in {duration:.2f} seconds")
        logger.info(
            f"Final Training RMSE : "
            f"{self.evals_result['validation_0']['rmse'][-1]:,.2f}"
        )
        logger.info(
            f"Final Test RMSE     : "
            f"{self.evals_result['validation_1']['rmse'][-1]:,.2f}"
        )
        logger.info("=" * 60)

    # ==========================================================
    # FIXED METHOD: save_model()
    #
    # ORIGINAL (broken):
    #   self.model.save_model(filepath)
    #   --> Crashes with "_estimator_type undefined" on newer
    #       XGBoost versions due to scikit-learn mixin conflict
    #
    # FIX:
    #   We now use joblib.dump() which:
    #   1. Works across ALL XGBoost and sklearn versions
    #   2. Serializes the entire Python object (not just weights)
    #   3. Is the recommended way to persist sklearn-style models
    #   4. Preserves all model attributes (feature_importances_,
    #      best_ntree_limit, etc.) that native save_model() might drop
    #
    # NOTE: We change the file extension from .json to .pkl
    #       Update config.yaml: saved_model: "models/saved/xgboost_house_model.pkl"
    # ==========================================================

    def save_model(self, filepath: str) -> None:
        """
        Saves the trained XGBoost model to disk using joblib.

        joblib is the standard scikit-learn compatible serialization
        library. It is faster than Python's built-in pickle for 
        large numpy arrays (like the ones inside XGBoost trees).

        Parameters
        ----------
        filepath : str - Where to save the model (.pkl extension)
        """
        if self.model is None:
            raise RuntimeError("No trained model to save.")

        # Ensure the directory exists before writing the file
        # exist_ok=True prevents an error if folder already exists
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # joblib.dump() serializes the entire XGBRegressor object
        # compress=3 applies moderate compression to reduce file size
        # (scale is 0=no compression to 9=maximum compression)
        joblib.dump(self.model, filepath, compress=3)

        logger.info(f"✅ Model saved successfully to: {filepath}")
        logger.info(f"   File size: "
                    f"{os.path.getsize(filepath) / 1024:.1f} KB")

    # ==========================================================
    # FIXED METHOD: load_model()
    #
    # Updated to match the new joblib-based save format.
    # ==========================================================

    def load_model(self, filepath: str) -> None:
        """
        Loads a previously saved XGBoost model from disk.

        Parameters
        ----------
        filepath : str - Path to the saved .pkl model file
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(
                f"No saved model found at: {filepath}\n"
                f"Please run the full pipeline first to train and save a model."
            )

        # joblib.load() deserializes the object back into memory
        # The loaded object is identical to the original trained model
        self.model = joblib.load(filepath)

        logger.info(f"✅ Model loaded successfully from: {filepath}")

    def save_metadata(self, filepath: str, extra_info: dict = None) -> None:
        """
        Saves model metadata (parameters, timestamp) as a YAML file.

        Parameters
        ----------
        filepath   : str  - Where to save the metadata YAML
        extra_info : dict - Any additional info (e.g., evaluation scores)
        """
        metadata = {
            'timestamp'   : datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'model_params': self.config['params'],
            'model_file'  : self.config['paths']['saved_model'],
            'save_format' : 'joblib_pkl'           # Document the save format
        }

        if extra_info:
            metadata.update(extra_info)

        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w') as f:
            yaml.dump(metadata, f, default_flow_style=False)

        logger.info(f"Model metadata saved to: {filepath}")
