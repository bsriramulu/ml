# =============================================
# tests/test_model.py
#
# UNIT TESTS for ModelTrainer and ModelEvaluator
# =============================================

import pytest
import numpy as np
import pandas as pd
import sys, os

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')
))

from src.model_trainer   import ModelTrainer
from src.model_evaluator import ModelEvaluator

# MODEL_CONFIG = {
#     'params': {
#         'n_estimators' : 10,       # Small number for fast testing
#         'max_depth'    : 3,
#         'learning_rate': 0.1,
#         'subsample'    : 0.8,
#         'colsample_bytree': 0.8,
#         'reg_alpha'    : 0.1,
#         'reg_lambda'   : 1.0,
#         'objective'    : 'reg:squarederror',
#         'random_state' : 42,
#         'n_jobs'       : -1
#     },
#     'training': {'verbose': False},
#     'paths'   : {'saved_model': 'models/saved/test_model.json',
#                  'model_metadata': 'models/saved/test_metadata.yaml'}
# }

# In tests/test_model.py, update MODEL_CONFIG paths section:

MODEL_CONFIG = {
    'params': {
        'n_estimators'    : 10,
        'max_depth'       : 3,
        'learning_rate'   : 0.1,
        'subsample'       : 0.8,
        'colsample_bytree': 0.8,
        'reg_alpha'       : 0.1,
        'reg_lambda'      : 1.0,
        'objective'       : 'reg:squarederror',
        'random_state'    : 42,
        'n_jobs'          : -1
    },
    'training': {'verbose': False},
    'paths': {
        # CHANGED: .json --> .pkl
        'saved_model'   : 'models/saved/test_model.pkl',
        'model_metadata': 'models/saved/test_metadata.yaml'
    }
}


EVAL_CONFIG = {
    'r2_thresholds': {
        'excellent': 0.90,
        'good'     : 0.75,
        'poor'     : 0.0
    }
}


class TestModelTrainer:
    """Test suite for ModelTrainer."""

    def setup_method(self):
        """Create simple dummy data before each test."""
        np.random.seed(42)
        n = 100
        # Simple linear data: y = 2*x
        self.X_train = pd.DataFrame({'x': np.random.rand(n)})
        self.y_train = pd.Series(self.X_train['x'] * 2)
        self.X_test  = pd.DataFrame({'x': np.random.rand(20)})
        self.y_test  = pd.Series(self.X_test['x'] * 2)
        self.trainer = ModelTrainer(MODEL_CONFIG)

    def test_model_is_none_before_build(self):
        """Model should be None before build() is called."""
        assert self.trainer.model is None

    def test_build_creates_model(self):
        """build() should create an XGBRegressor instance."""
        import xgboost as xgb
        self.trainer.build()
        assert self.trainer.model is not None
        assert isinstance(self.trainer.model, xgb.XGBRegressor)

    def test_train_without_build_raises_error(self):
        """train() should raise RuntimeError if build() wasn't called."""
        with pytest.raises(RuntimeError):
            self.trainer.train(
                self.X_train, self.y_train,
                self.X_test, self.y_test
            )

    def test_model_makes_predictions_after_training(self):
        """After training, model should successfully predict values."""
        self.trainer.build()
        self.trainer.train(
            self.X_train, self.y_train,
            self.X_test, self.y_test
        )
        predictions = self.trainer.model.predict(self.X_test)
        assert len(predictions) == len(self.X_test)
        assert not np.any(np.isnan(predictions)), \
            "Predictions should not contain NaN values"
        
    def test_model_can_be_saved_and_loaded(self):
        """
        Verify that a trained model can be saved to disk
        and loaded back, producing IDENTICAL predictions.
        """
        import tempfile

        self.trainer.build()
        self.trainer.train(
            self.X_train, self.y_train,
            self.X_test,  self.y_test
        )

        # Get predictions BEFORE saving
        predictions_before = self.trainer.model.predict(self.X_test)

        with tempfile.TemporaryDirectory() as tmpdir:
            model_path = os.path.join(tmpdir, "test_model.pkl")

            # Save the model
            self.trainer.save_model(model_path)

            # Verify the file was created
            assert os.path.exists(model_path), \
                "Model file should exist after save_model()"

            # Load the model into a NEW trainer instance
            new_trainer = ModelTrainer(MODEL_CONFIG)
            new_trainer.load_model(model_path)

            # Get predictions AFTER loading
            predictions_after = new_trainer.model.predict(self.X_test)

            # Predictions must be IDENTICAL before and after save/load
            np.testing.assert_array_almost_equal(
                predictions_before,
                predictions_after,
                decimal=4,
                err_msg="Predictions should be identical after save/load"
            )


class TestModelEvaluator:
    """Test suite for ModelEvaluator."""

    def setup_method(self):
        """Create dummy actual and predicted values."""
        self.evaluator   = ModelEvaluator(EVAL_CONFIG)
        self.y_actual    = pd.Series([300000, 400000, 250000, 350000])
        self.y_predicted = np.array([295000, 405000, 248000, 352000])

    def test_compute_metrics_returns_dict(self):
        """compute_metrics() should return a dictionary."""
        metrics = self.evaluator.compute_metrics(
            self.y_actual, self.y_predicted
        )
        assert isinstance(metrics, dict)

    def test_metrics_keys_exist(self):
        """All expected metric keys should be present."""
        metrics = self.evaluator.compute_metrics(
            self.y_actual, self.y_predicted
        )
        for key in ['RMSE', 'MAE', 'R2', 'MAPE']:
            assert key in metrics, f"Missing metric: {key}"

    def test_perfect_predictions_give_r2_of_1(self):
        """Perfect predictions should yield R² = 1.0."""
        metrics = self.evaluator.compute_metrics(
            self.y_actual,
            self.y_actual.values  # Predicted = Actual = Perfect!
        )
        assert abs(metrics['R2'] - 1.0) < 1e-9
