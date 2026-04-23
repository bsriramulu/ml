# =============================================
# tests/test_data_generator.py  (FIXED VERSION)
#
# CHANGES SUMMARY:
# 1. test_reproducibility_with_seed updated with
#    a comment explaining WHY it now works correctly
#    with the local RandomState fix
# =============================================

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')
))

from src.data_generator import DataGenerator

TEST_CONFIG = {
    'num_houses' : 100,
    'random_seed': 42,
    'features': {
        'size_sqft'         : {'min': 800,  'max': 4000},
        'bedrooms'          : {'min': 1,    'max': 6},
        'house_age'         : {'min': 0,    'max': 50},
        'neighborhood_score': {'min': 1,    'max': 10},
        'has_garage'        : {'options': [0, 1]},
        'neighborhood_type' : {'options': ['Urban', 'Suburban', 'Rural']}
    },
    'price_formula': {
        'size_coefficient'        : 120,
        'bedroom_coefficient'     : 15000,
        'age_coefficient'         : -1500,
        'neighborhood_coefficient': 20000,
        'garage_bonus'            : 25000,
        'noise_std'               : 20000
    }
}


class TestDataGenerator:
    """Test suite for DataGenerator class."""

    def setup_method(self):
        """Runs before each test method."""
        self.generator = DataGenerator(TEST_CONFIG)

    def test_generate_returns_dataframe(self):
        """Verify generate() returns a pandas DataFrame."""
        df = self.generator.generate()
        assert isinstance(df, pd.DataFrame), \
            "generate() should return a DataFrame"

    def test_generate_correct_number_of_rows(self):
        """Verify the dataset has the correct number of houses."""
        df = self.generator.generate()
        assert len(df) == TEST_CONFIG['num_houses'], \
            f"Expected {TEST_CONFIG['num_houses']} rows, got {len(df)}"

    def test_generate_has_all_columns(self):
        """Verify all expected columns are present."""
        df = self.generator.generate()
        expected_columns = [
            'size_sqft', 'bedrooms', 'house_age',
            'neighborhood_score', 'has_garage',
            'neighborhood_type', 'price'
        ]
        for col in expected_columns:
            assert col in df.columns, f"Missing column: {col}"

    def test_prices_are_positive(self):
        """Verify all generated prices are positive."""
        df = self.generator.generate()
        assert (df['price'] > 0).all(), \
            "All house prices should be positive"

    def test_reproducibility_with_seed(self):
        """
        Verify same seed produces same data across two instances.

        FIX EXPLANATION:
        ----------------
        Previously used np.random.seed() (global state), which caused
        this test to FAIL because:
          - gen1.__init__() sets global seed to 42
          - gen2.__init__() sets global seed to 42 AGAIN
          - gen1.generate() runs and advances the global state N steps
          - gen2.generate() runs but starts from step N (not step 0!)
          --> df1 != df2 --> TEST FAILS

        Now uses self.rng = np.random.RandomState(seed) (local state):
          - gen1 has its OWN rng starting at position 0 of seed 42
          - gen2 has its OWN rng starting at position 0 of seed 42
          - gen1.generate() advances gen1.rng (does NOT affect gen2.rng)
          - gen2.generate() starts fresh from position 0 of seed 42
          --> df1 == df2 --> TEST PASSES
        """
        gen1 = DataGenerator(TEST_CONFIG)
        gen2 = DataGenerator(TEST_CONFIG)

        # Run other numpy random operations between creating and
        # using the generators to prove isolation from global state
        _ = np.random.randint(0, 9999, 100)   # This must NOT affect gen2

        df1 = gen1.generate()
        df2 = gen2.generate()

        pd.testing.assert_frame_equal(
            df1, df2,
            obj="Two DataGenerators with same seed must produce identical data"
        )

    def test_different_seeds_produce_different_data(self):
        """
        Verify that different seeds produce different datasets.
        This ensures the seed is actually being used.
        """
        config_seed_1 = {**TEST_CONFIG, 'random_seed': 1}
        config_seed_2 = {**TEST_CONFIG, 'random_seed': 2}

        gen1 = DataGenerator(config_seed_1)
        gen2 = DataGenerator(config_seed_2)

        df1 = gen1.generate()
        df2 = gen2.generate()

        # At least one column should differ between the two datasets
        any_column_differs = any(
            not df1[col].equals(df2[col])
            for col in df1.columns
            if col != 'neighborhood_type'   # skip text column
        )

        assert any_column_differs, \
            "Different seeds should produce different datasets"

    def test_bedroom_range(self):
        """Verify bedrooms are within configured range."""
        df = self.generator.generate()
        assert df['bedrooms'].min() >= TEST_CONFIG['features']['bedrooms']['min']
        assert df['bedrooms'].max() <  TEST_CONFIG['features']['bedrooms']['max']

    def test_rng_is_local_instance(self):
        """
        Verify the generator uses a local RandomState instance,
        not the global numpy random state.
        """
        generator = DataGenerator(TEST_CONFIG)

        # The rng attribute should exist and be a RandomState instance
        assert hasattr(generator, 'rng'), \
            "DataGenerator should have a 'rng' attribute"
        assert isinstance(generator.rng, np.random.RandomState), \
            "rng should be a np.random.RandomState instance (local state)"
