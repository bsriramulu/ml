# =============================================
# src/data_preprocessor.py  (FIXED VERSION)
#
# CHANGES SUMMARY:
# 1. Fixed select_dtypes() deprecation warning
#    from pandas 3.x regarding 'object' dtype
#
# WARNING SEEN:
#   Pandas4Warning: For backward compatibility,
#   'str' dtypes are included by select_dtypes
#   when 'object' dtype is specified. This behavior
#   is deprecated and will be removed in a future version.
#   Explicitly pass 'str' to include to select them.
# =============================================

import pandas as pd
import numpy as np
import logging
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class DataPreprocessor:
    """
    Handles all data cleaning and preparation steps.

    Attributes
    ----------
    config        : dict - The 'data' section from config.yaml
    label_encoders: dict - Stores fitted LabelEncoders per column
    """

    def __init__(self, config: dict):
        """
        Parameters
        ----------
        config : dict - Full data configuration from config.yaml
        """
        self.config         = config
        self.label_encoders = {}

        logger.info("DataPreprocessor initialized.")

    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Converts text columns (categories) into numbers.

        FIX: Updated select_dtypes() to explicitly include both
             'object' and 'str' dtypes to support both pandas 2.x
             and pandas 3.x without deprecation warnings.

        Parameters
        ----------
        df : pd.DataFrame - Raw dataset with text columns

        Returns
        -------
        pd.DataFrame - Dataset with all columns as numbers
        """
        df_encoded = df.copy()

        # ----------------------------------------------------------
        # FIX: select_dtypes() deprecation warning
        #
        # BEFORE (triggers Pandas4Warning in pandas 3.x):
        #   categorical_columns = df_encoded.select_dtypes(
        #       include=['object']
        #   ).columns.tolist()
        #
        # In pandas 3.x, 'object' dtype no longer automatically
        # includes 'str' (StringDtype) columns. Passing 'object'
        # alone triggers a deprecation warning because the behavior
        # is changing in a future version.
        #
        # AFTER (works correctly in both pandas 2.x and 3.x):
        #   We explicitly include BOTH 'object' and 'str' to catch
        #   all text-based columns regardless of pandas version.
        #   This is future-proof and warning-free.
        # ----------------------------------------------------------
        categorical_columns = df_encoded.select_dtypes(
            include=['object', 'str']    # <-- FIX: explicit 'str' added
        ).columns.tolist()

        logger.info(
            f"Encoding {len(categorical_columns)} "
            f"categorical columns: {categorical_columns}"
        )

        for col in categorical_columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df_encoded[col])
            self.label_encoders[col] = le

            logger.debug(
                f"  Encoded '{col}': "
                f"{dict(zip(le.classes_, le.transform(le.classes_)))}"
            )

        return df_encoded

    def split_features_target(
        self,
        df: pd.DataFrame,
        target_column: str = 'price'
    ):
        """
        Separates the DataFrame into features (X) and target (y).

        Parameters
        ----------
        df            : pd.DataFrame - Full processed dataset
        target_column : str          - Name of the column to predict

        Returns
        -------
        tuple: (X, y)
        """
        X = df.drop(target_column, axis=1)
        y = df[target_column]

        logger.info(
            f"Features (X) shape: {X.shape} | "
            f"Target (y) shape:   {y.shape}"
        )

        return X, y

    def split_train_test(self, X: pd.DataFrame, y: pd.Series):
        """
        Splits data into training and testing sets.

        Parameters
        ----------
        X : pd.DataFrame - Input features
        y : pd.Series    - Target values

        Returns
        -------
        tuple: (X_train, X_test, y_train, y_test)
        """
        test_size   = self.config['test_size']
        random_seed = self.config['random_seed']

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size    = test_size,
            random_state = random_seed
        )

        logger.info(
            f"Data split complete | "
            f"Train: {len(X_train)} houses | "
            f"Test:  {len(X_test)} houses"
        )

        return X_train, X_test, y_train, y_test

    def preprocess(self, df: pd.DataFrame):
        """
        Master method that runs the full preprocessing pipeline.

        Parameters
        ----------
        df : pd.DataFrame - Raw dataset from DataGenerator

        Returns
        -------
        tuple: (X_train, X_test, y_train, y_test, df_processed)
        """
        logger.info("Starting preprocessing pipeline...")

        df_processed                          = self.encode_categoricals(df)
        X, y                                  = self.split_features_target(df_processed)
        X_train, X_test, y_train, y_test      = self.split_train_test(X, y)

        logger.info("Preprocessing pipeline complete.")

        return X_train, X_test, y_train, y_test, df_processed

    def save_processed_data(
        self,
        df_processed: pd.DataFrame,
        filepath: str
    ) -> None:
        """
        Saves the processed dataset to disk.

        Parameters
        ----------
        df_processed : pd.DataFrame - Processed dataset
        filepath     : str          - Output file path
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df_processed.to_csv(filepath, index=False)
        logger.info(f"Processed data saved to: {filepath}")

    def save_encoders(self, filepath: str) -> None:
        """
        Saves fitted label encoders using joblib.

        Parameters
        ----------
        filepath : str - Where to save the encoders
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.label_encoders, filepath)
        logger.info(f"Label encoders saved to: {filepath}")

    def load_encoders(self, filepath: str) -> None:
        """
        Loads previously saved label encoders from disk.

        Parameters
        ----------
        filepath : str - Where the encoders were saved
        """
        self.label_encoders = joblib.load(filepath)
        logger.info(f"Label encoders loaded from: {filepath}")
