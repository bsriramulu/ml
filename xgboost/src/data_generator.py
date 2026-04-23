# =============================================
# src/data_generator.py  (FIXED VERSION)
#
# CHANGES SUMMARY:
# 1. Replaced np.random.seed() (global state) with
#    np.random.RandomState() (local instance state)
#
# WHY THIS FIXES THE TEST:
#    Global seed:  shared across ALL numpy calls in the process.
#                  Once gen1 uses it, the state advances and
#                  gen2 gets different numbers even with same seed.
#
#    Local RandomState: Each DataGenerator instance gets its OWN
#                       independent random number generator that
#                       always starts fresh from the given seed.
#                       gen1 and gen2 are completely isolated.
# =============================================

import numpy as np
import pandas as pd
import logging
import os

logger = logging.getLogger(__name__)


class DataGenerator:
    """
    Generates a synthetic house pricing dataset.

    Attributes
    ----------
    config      : dict               - Full data configuration
    num_houses  : int                - Number of houses to generate
    random_seed : int                - Seed for reproducibility
    features    : dict               - Feature range configurations
    formula     : dict               - Price formula coefficients
    rng         : np.random.RandomState - LOCAL random number generator
                                         (isolated from global numpy state)
    """

    def __init__(self, config: dict):
        """
        Initialize the DataGenerator with configuration settings.

        Parameters
        ----------
        config : dict - The 'data' section from config.yaml
        """
        self.config      = config
        self.num_houses  = config['num_houses']
        self.random_seed = config['random_seed']
        self.features    = config['features']
        self.formula     = config['price_formula']

        # ----------------------------------------------------------
        # FIX: Use a LOCAL RandomState instance instead of the
        # global np.random.seed()
        #
        # BEFORE (global state - caused test failure):
        #   np.random.seed(self.random_seed)
        #   # Problem: this sets the GLOBAL numpy seed shared by
        #   # all code in the process. The first DataGenerator
        #   # instance advances the global state, so the second
        #   # instance starts from a different position.
        #
        # AFTER (local state - fixes the test):
        #   self.rng = np.random.RandomState(self.random_seed)
        #   # Each DataGenerator has its OWN random number generator.
        #   # No matter how many instances you create or what other
        #   # code runs between them, each instance ALWAYS starts
        #   # fresh from seed 42 independently.
        # ----------------------------------------------------------
        self.rng = np.random.RandomState(self.random_seed)

        logger.info(
            f"DataGenerator initialized | "
            f"Houses: {self.num_houses} | "
            f"Seed: {self.random_seed} | "
            f"Using: local RandomState (isolated)"
        )

    def _generate_features(self) -> pd.DataFrame:
        """
        Private method to generate all input feature columns.

        FIX: All np.random.* calls replaced with self.rng.*
             to use the local RandomState instead of global state.

        Returns
        -------
        pd.DataFrame - Feature columns (no price column yet)
        """
        logger.debug("Generating feature columns...")

        f = self.features

        # ----------------------------------------------------------
        # FIX: Replace np.random.randint() --> self.rng.randint()
        #      Replace np.random.choice()  --> self.rng.choice()
        #
        # self.rng is our LOCAL RandomState object.
        # It has the same methods as np.random but operates
        # on its own independent state.
        # ----------------------------------------------------------
        features_dict = {
            'size_sqft': self.rng.randint(
                f['size_sqft']['min'],
                f['size_sqft']['max'],
                self.num_houses
            ),
            'bedrooms': self.rng.randint(
                f['bedrooms']['min'],
                f['bedrooms']['max'],
                self.num_houses
            ),
            'house_age': self.rng.randint(
                f['house_age']['min'],
                f['house_age']['max'],
                self.num_houses
            ),
            'neighborhood_score': self.rng.randint(
                f['neighborhood_score']['min'],
                f['neighborhood_score']['max'],
                self.num_houses
            ),
            'has_garage': self.rng.choice(
                f['has_garage']['options'],
                self.num_houses
            ),
            'neighborhood_type': self.rng.choice(
                f['neighborhood_type']['options'],
                self.num_houses
            )
        }

        return pd.DataFrame(features_dict)

    def _calculate_price(self, df: pd.DataFrame) -> np.ndarray:
        """
        Private method to calculate house prices using a formula.

        FIX: np.random.normal() replaced with self.rng.normal()

        Parameters
        ----------
        df : pd.DataFrame - Features DataFrame

        Returns
        -------
        np.ndarray - Array of calculated house prices
        """
        logger.debug("Calculating house prices from formula...")

        p = self.formula

        price = (
            (df['size_sqft']          * p['size_coefficient'])       +
            (df['bedrooms']           * p['bedroom_coefficient'])     +
            (df['house_age']          * p['age_coefficient'])         +
            (df['neighborhood_score'] * p['neighborhood_coefficient'])+
            (df['has_garage']         * p['garage_bonus'])            +
            # FIX: self.rng.normal() instead of np.random.normal()
            self.rng.normal(0, p['noise_std'], self.num_houses)
        )

        return price

    def generate(self) -> pd.DataFrame:
        """
        Main public method: Generates and returns the complete dataset.

        Returns
        -------
        pd.DataFrame - Complete dataset with features AND price column
        """
        logger.info("Starting dataset generation...")

        df         = self._generate_features()
        df['price'] = self._calculate_price(df)

        logger.info(
            f"Dataset generated | "
            f"Shape: {df.shape} | "
            f"Price range: ${df['price'].min():,.0f}"
            f" - ${df['price'].max():,.0f}"
        )

        return df

    def save(self, df: pd.DataFrame, filepath: str) -> None:
        """
        Saves the generated DataFrame to a CSV file.

        Parameters
        ----------
        df       : pd.DataFrame - The dataset to save
        filepath : str          - Where to save the file
        """
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        df.to_csv(filepath, index=False)
        logger.info(f"Raw data saved to: {filepath}")
