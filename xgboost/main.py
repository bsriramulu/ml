# =============================================
# main.py
#
# THE MASTER ENTRY POINT
#
# This is the single file you run to execute 
# the ENTIRE project pipeline end to end:
#
# 1. Load configuration
# 2. Set up logging
# 3. Generate data
# 4. Preprocess data
# 5. Train XGBoost model
# 6. Evaluate performance
# 7. Generate all visualizations
# 8. Make sample predictions
#
# Run this with:
#   python main.py
# =============================================

import yaml
import logging
import os
import sys

from dotenv import load_dotenv

# Add project root to path so all imports work correctly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Load environment variables from .env file
# This must happen BEFORE importing any modules that use them
load_dotenv()

# Import our custom modules
from src.logger_setup     import setup_logger
from src.data_generator   import DataGenerator
from src.data_preprocessor import DataPreprocessor
from src.model_trainer    import ModelTrainer
from src.model_evaluator  import ModelEvaluator
from src.visualizer       import Visualizer
from src.predictor        import Predictor


def load_config(config_path: str = "config/config.yaml") -> dict:
    """
    Loads the YAML configuration file into a Python dictionary.

    YAML is a human-readable format for storing settings.
    It is much cleaner than writing settings in Python code because:
    1. Non-programmers can read and edit it
    2. Settings are centralized in one place
    3. No code changes needed to tune the model

    Parameters
    ----------
    config_path : str - Path to config.yaml

    Returns
    -------
    dict - All project settings as a nested dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    """
    Orchestrates the full ML pipeline from data to predictions.
    """

    # =========================================================
    # PHASE 0: SETUP
    # Load configuration and initialize logging
    # =========================================================
    config = load_config("config/config.yaml")
    setup_logger(config['logging'])

    logger = logging.getLogger(__name__)
    logger.info("=" * 60)
    logger.info(f"  {config['project']['name']} v{config['project']['version']}")
    logger.info("  Starting Full ML Pipeline")
    logger.info("=" * 60)

    # =========================================================
    # PHASE 1: DATA GENERATION
    # Create our synthetic house dataset
    # =========================================================
    logger.info("\n--- PHASE 1: DATA GENERATION ---")
    logger.info("-" * 40)

    generator = DataGenerator(config['data'])
    df_raw    = generator.generate()

    # Save the raw data to disk for reference
    generator.save(df_raw, config['data']['paths']['raw_data'])

    logger.info(f"Generated dataset shape: {df_raw.shape}")
    logger.info(f"Sample data:\n{df_raw.head(3).to_string()}")

    # =========================================================
    # PHASE 2: DATA PREPROCESSING
    # Encode categories, split train/test
    # =========================================================
    logger.info("\n--- PHASE 2: DATA PREPROCESSING ---")
    logger.info("-" * 40)

    preprocessor = DataPreprocessor(config['data'])

    X_train, X_test, y_train, y_test, df_processed = \
        preprocessor.preprocess(df_raw)

    # Save processed data and encoders
    preprocessor.save_processed_data(
        df_processed,
        config['data']['paths']['processed_data']
    )
    preprocessor.save_encoders("models/saved/label_encoders.pkl")

    logger.info(f"Training samples : {len(X_train)}")
    logger.info(f"Testing samples  : {len(X_test)}")
    logger.info(f"Feature columns  : {list(X_train.columns)}")

    # =========================================================
    # PHASE 3: MODEL TRAINING
    # Build and train the XGBoost model
    # =========================================================
    logger.info("\n--- PHASE 3: MODEL TRAINING ---")
    logger.info("-" * 40)

    trainer = ModelTrainer(config['model'])
    trainer.build()
    trainer.train(X_train, y_train, X_test, y_test)

    # Save the trained model and its metadata
    trainer.save_model(config['model']['paths']['saved_model'])

    # =========================================================
    # PHASE 4: MODEL EVALUATION
    # Measure how well our model performs
    # =========================================================
    logger.info("\n--- PHASE 4: MODEL EVALUATION ---")
    logger.info("-" * 40)

    y_predicted = trainer.model.predict(X_test)
    evaluator   = ModelEvaluator(config['evaluation'])
    metrics     = evaluator.compute_metrics(y_test, y_predicted)

    # Save metadata including evaluation scores
    trainer.save_metadata(
        config['model']['paths']['model_metadata'],
        extra_info={
            'evaluation_metrics': {k: float(v) for k, v in metrics.items()}
        }
    )

    # Generate and save the performance report
    evaluator.generate_report(
        y_test, y_predicted,
        config['outputs']['reports']['performance_report']
    )

    # =========================================================
    # PHASE 5: VISUALIZATION
    # Generate all charts and save to outputs/plots/
    # =========================================================
    logger.info("\n--- PHASE 5: GENERATING VISUALIZATIONS ---")
    logger.info("-" * 40)

    visualizer = Visualizer(config['outputs']['plots'])

    # Chart 1: Feature Importance
    visualizer.plot_feature_importance(
        trainer.model,
        list(X_train.columns)
    )

    # Chart 2: Learning Curve (The Error Mountain!)
    visualizer.plot_learning_curve(trainer.evals_result)

    # Chart 3: Predicted vs Actual
    visualizer.plot_prediction_vs_actual(y_test, y_predicted)

    # Chart 4: Residuals Analysis
    visualizer.plot_residuals(y_test, y_predicted)

    # logger.info("All visualizations saved to outputs/plots/")
    logger.info("All visualizations saved to outputs/plots/")

    # =========================================================
    # PHASE 6: SAMPLE PREDICTIONS
    # Demonstrate real-world prediction capability
    # =========================================================
    logger.info("\n--- PHASE 6: SAMPLE PREDICTIONS ---")
    logger.info("-" * 40)

    predictor = Predictor(
        model          = trainer.model,
        label_encoders = preprocessor.label_encoders
    )

    # Define several new houses to predict
    new_houses = [
        {
            'size_sqft'         : 2500,
            'bedrooms'          : 3,
            'house_age'         : 10,
            'neighborhood_score': 8,
            'has_garage'        : 1,
            'neighborhood_type' : 'Urban'
        },
        {
            'size_sqft'         : 1200,
            'bedrooms'          : 2,
            'house_age'         : 35,
            'neighborhood_score': 4,
            'has_garage'        : 0,
            'neighborhood_type' : 'Rural'
        },
        {
            'size_sqft'         : 3800,
            'bedrooms'          : 5,
            'house_age'         : 2,
            'neighborhood_score': 9,
            'has_garage'        : 1,
            'neighborhood_type' : 'Suburban'
        }
    ]

    logger.info("\nPredicting prices for 3 new houses:")
    logger.info("-" * 50)

    for i, house in enumerate(new_houses, start=1):
        price = predictor.predict(house)
        logger.info(
            f"House {i}: "
            f"{house['size_sqft']} sqft | "
            f"{house['bedrooms']} bed | "
            f"{house['neighborhood_type']} | "
            f"Score {house['neighborhood_score']} | "
            f"Garage: {'Yes' if house['has_garage'] else 'No'} "
            f"--> Predicted: ${price:,.2f}"
        )

    # =========================================================
    # PIPELINE COMPLETE
    # =========================================================
    logger.info("\n" + "=" * 60)
    logger.info("\nPIPELINE COMPLETE!")
    logger.info("=" * 60)
    logger.info("OUTPUT FILES GENERATED:")
    logger.info(f"  Raw Data       : {config['data']['paths']['raw_data']}")
    logger.info(f"  Processed Data : {config['data']['paths']['processed_data']}")
    logger.info(f"  Trained Model  : {config['model']['paths']['saved_model']}")
    logger.info(f"  Report         : {config['outputs']['reports']['performance_report']}")
    logger.info(f"  Plots          : outputs/plots/")
    logger.info(f"  Logs           : {config['logging']['log_file']}")
    logger.info("=" * 60)


if __name__ == "__main__":
    # This block only runs when you execute: python main.py
    # It does NOT run when this file is imported by another module
    main()
