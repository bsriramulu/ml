# =============================================
# src/predictor.py
#
# RESPONSIBILITY: Uses the trained model to 
# predict prices for new, unseen houses.
#
# This is the "real world deployment" step!
# After all the training is done, this is 
# what end-users interact with.
# =============================================

import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class Predictor:
    """
    Makes predictions on new house data using a trained model.

    Attributes
    ----------
    model          : XGBRegressor  - Trained XGBoost model
    label_encoders : dict          - Fitted encoders for categorical cols
    """

    def __init__(self, model, label_encoders: dict):
        """
        Parameters
        ----------
        model          : XGBRegressor - Trained model from ModelTrainer
        label_encoders : dict         - Encoders from DataPreprocessor
        """
        self.model          = model
        self.label_encoders = label_encoders

        logger.info("Predictor initialized.")

    def prepare_input(self, house_data: dict) -> pd.DataFrame:
        """
        Converts a raw house dictionary into model-ready format.

        When a user provides data like:
        {'size_sqft': 2500, 'neighborhood_type': 'Urban', ...}

        We need to:
        1. Convert it to a DataFrame
        2. Encode the text columns using the SAME encoders
           used during training

        Parameters
        ----------
        house_data : dict - Raw house features as a dictionary

        Returns
        -------
        pd.DataFrame - Encoded, model-ready input
        """
        logger.debug(f"Preparing input: {house_data}")

        # Convert dictionary to a one-row DataFrame
        df = pd.DataFrame([house_data])

        # Apply saved encoders to categorical columns
        for col, encoder in self.label_encoders.items():
            if col in df.columns:
                df[col] = encoder.transform(df[col])
                logger.debug(f"Encoded '{col}': {house_data[col]} --> "
                             f"{df[col].values[0]}")

        return df

    def predict(self, house_data: dict) -> float:
        """
        Predicts the price for a single house.

        Parameters
        ----------
        house_data : dict - Raw house features

        Returns
        -------
        float - Predicted house price in dollars
        """
        # Prepare the input for the model
        df_input = self.prepare_input(house_data)

        # Run through all 200 trees and return the final price
        predicted_price = self.model.predict(df_input)[0]

        logger.info(f"Prediction complete: ${predicted_price:,.2f}")
        return float(predicted_price)

    def predict_batch(self, houses_list: list) -> pd.DataFrame:
        """
        Predicts prices for multiple houses at once.

        Parameters
        ----------
        houses_list : list - List of house dictionaries

        Returns
        -------
        pd.DataFrame - Input data with a 'predicted_price' column added
        """
        logger.info(f"Batch predicting for {len(houses_list)} houses...")

        predictions = []
        for i, house in enumerate(houses_list):
            price = self.predict(house)
            predictions.append({**house, 'predicted_price': price})
            logger.debug(f"  House {i+1}: ${price:,.2f}")

        result_df = pd.DataFrame(predictions)
        logger.info("Batch prediction complete.")
        return result_df
