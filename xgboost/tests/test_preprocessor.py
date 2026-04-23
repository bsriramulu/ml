# =============================================
# tests/test_preprocessor.py
#
# UNIT TESTS for DataPreprocessor class.
#
# What we are testing:
# --------------------
# 1. Categorical encoding (text --> numbers)
# 2. Feature/target separation (X and y split)
# 3. Train/test splitting (80/20 split)
# 4. Full preprocessing pipeline
# 5. Saving and loading label encoders
# 6. Edge cases (missing columns, bad input)
#
# Run these tests with:
#   pytest tests/test_preprocessor.py -v
# =============================================

import pytest
import pandas as pd
import numpy as np
import os
import sys
import tempfile

# Add the project root to path so we can import src modules
# os.path.abspath resolves the full path regardless of where
# you run pytest from
sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(__file__), '..')
))

from src.data_preprocessor import DataPreprocessor


# =============================================
# TEST CONFIGURATION
# Mirrors the structure of config.yaml but with
# smaller values to make tests run faster
# =============================================

TEST_CONFIG = {
    'num_houses' : 200,
    'random_seed': 42,
    'test_size'  : 0.2,   # 20% goes to test set
    'train_size' : 0.8,   # 80% goes to training set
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
    },
    'paths': {
        'raw_data'      : 'data/raw/house_data_raw.csv',
        'processed_data': 'data/processed/house_data_processed.csv'
    }
}


# =============================================
# PYTEST FIXTURE
# A fixture is a reusable piece of test setup.
# Instead of creating a fresh DataFrame in every
# single test, we define it ONCE here and inject
# it into any test that needs it.
#
# @pytest.fixture tells pytest: "This function
# provides shared test data."
# =============================================

@pytest.fixture
def sample_raw_dataframe():
    """
    Creates a small, realistic raw dataset for testing.

    This mimics the output of DataGenerator.generate()
    with a mix of numeric and categorical columns,
    exactly as our real pipeline would produce.

    Returns
    -------
    pd.DataFrame - Raw house dataset with text categories
    """
    np.random.seed(42)
    n = 50  # 50 houses is enough for unit testing

    df = pd.DataFrame({
        'size_sqft'         : np.random.randint(800, 4000, n),
        'bedrooms'          : np.random.randint(1, 6, n),
        'house_age'         : np.random.randint(0, 50, n),
        'neighborhood_score': np.random.randint(1, 10, n),
        'has_garage'        : np.random.choice([0, 1], n),

        # This is the CATEGORICAL column - contains text values
        # Our preprocessor must convert these to numbers
        'neighborhood_type' : np.random.choice(
            ['Urban', 'Suburban', 'Rural'], n
        ),

        # Target variable - what we want to predict
        'price': np.random.uniform(150000, 700000, n)
    })

    return df


@pytest.fixture
def preprocessor():
    """
    Creates a fresh DataPreprocessor instance for each test.

    Using a fixture ensures every test starts with a CLEAN
    preprocessor with no leftover state from previous tests.

    Returns
    -------
    DataPreprocessor - Fresh instance with TEST_CONFIG settings
    """
    return DataPreprocessor(TEST_CONFIG)


@pytest.fixture
def preprocessor_with_encoded_data(preprocessor, sample_raw_dataframe):
    """
    Composite fixture: returns a preprocessor that has ALREADY
    encoded the sample data.

    This is useful for tests that need to test steps AFTER
    encoding (like splitting) without repeating the encoding step.

    Returns
    -------
    tuple: (DataPreprocessor, pd.DataFrame)
        - preprocessor: has fitted label_encoders from the data
        - df_encoded  : the encoded version of sample_raw_dataframe
    """
    df_encoded = preprocessor.encode_categoricals(sample_raw_dataframe)
    return preprocessor, df_encoded


# =============================================
# TEST CLASS 1: Initialization Tests
# Verify the DataPreprocessor sets up correctly
# =============================================

class TestDataPreprocessorInit:
    """Tests for DataPreprocessor initialization."""

    def test_preprocessor_initializes(self, preprocessor):
        """
        Verify that DataPreprocessor can be instantiated
        without raising any errors.
        """
        assert preprocessor is not None

    def test_label_encoders_empty_at_init(self, preprocessor):
        """
        Before any encoding is done, label_encoders should
        be an empty dictionary. Encoders are only created
        AFTER encode_categoricals() is called.
        """
        assert isinstance(preprocessor.label_encoders, dict), \
            "label_encoders should be a dict"
        assert len(preprocessor.label_encoders) == 0, \
            "label_encoders should be empty before encoding"

    def test_config_stored_correctly(self, preprocessor):
        """
        Verify the config is stored correctly and the
        test_size matches what we configured.
        """
        assert preprocessor.config['test_size'] == 0.2, \
            "test_size should be 0.2 as configured"

        assert preprocessor.config['random_seed'] == 42, \
            "random_seed should be 42 as configured"


# =============================================
# TEST CLASS 2: Categorical Encoding Tests
# Verify text columns are correctly converted to numbers
# =============================================

class TestEncodeCategoricals:
    """Tests for the encode_categoricals() method."""

    def test_encode_returns_dataframe(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        encode_categoricals() should return a DataFrame,
        not a numpy array or any other type.
        """
        result = preprocessor.encode_categoricals(sample_raw_dataframe)

        assert isinstance(result, pd.DataFrame), \
            "encode_categoricals() must return a pd.DataFrame"

    def test_neighborhood_type_is_numeric_after_encoding(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        The 'neighborhood_type' column starts as text ('Urban',
        'Suburban', 'Rural'). After encoding, it must be numeric.

        dtype check: pandas uses 'object' for text columns
        and int/float for numeric columns.
        """
        df_encoded = preprocessor.encode_categoricals(sample_raw_dataframe)

        assert df_encoded['neighborhood_type'].dtype != object, \
            "neighborhood_type should be numeric after encoding"

        assert pd.api.types.is_integer_dtype(
            df_encoded['neighborhood_type']
        ), "neighborhood_type should be an integer dtype after encoding"

    def test_numeric_columns_unchanged_after_encoding(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        Encoding should ONLY affect text (categorical) columns.
        All numeric columns like size_sqft, bedrooms, price, etc.
        must remain exactly the same.

        This is critical: we don't want to accidentally change 
        numeric data when processing text columns.
        """
        df_encoded = preprocessor.encode_categoricals(sample_raw_dataframe)

        numeric_cols = [
            'size_sqft', 'bedrooms', 'house_age',
            'neighborhood_score', 'has_garage', 'price'
        ]

        for col in numeric_cols:
            pd.testing.assert_series_equal(
                sample_raw_dataframe[col],
                df_encoded[col],
                check_names=True,
                obj=f"Column '{col}' should be unchanged after encoding"
            )

    def test_encoded_values_are_within_valid_range(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        LabelEncoder assigns integers starting from 0.
        For 3 categories (Urban, Suburban, Rural), the 
        valid encoded values are 0, 1, and 2 only.
        No other values should appear.
        """
        df_encoded = preprocessor.encode_categoricals(sample_raw_dataframe)
        num_categories = 3  # Urban, Suburban, Rural

        unique_values = df_encoded['neighborhood_type'].unique()

        for val in unique_values:
            assert 0 <= val < num_categories, \
                f"Encoded value {val} is out of valid range [0, {num_categories-1}]"

    def test_label_encoders_populated_after_encoding(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        After encoding, the preprocessor's label_encoders dict
        should contain one encoder for each categorical column.

        We need these saved encoders later to encode new house 
        data during prediction.
        """
        preprocessor.encode_categoricals(sample_raw_dataframe)

        assert len(preprocessor.label_encoders) > 0, \
            "label_encoders should be populated after encoding"

        assert 'neighborhood_type' in preprocessor.label_encoders, \
            "label_encoders should contain 'neighborhood_type'"

    def test_encoding_is_consistent(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        The same text value should ALWAYS map to the same number.
        For example, 'Urban' should always become 2 (or whatever 
        number it gets), never a different number on a second run.

        This verifies LabelEncoder is deterministic.
        """
        df_encoded = preprocessor.encode_categoricals(sample_raw_dataframe)

        # Get the mapping by looking at original vs encoded
        original = sample_raw_dataframe['neighborhood_type']
        encoded  = df_encoded['neighborhood_type']

        # Build the mapping: text value --> encoded integer
        mapping = dict(zip(original, encoded))

        # Verify every row matches the expected mapping
        for orig_val, enc_val in zip(original, encoded):
            assert mapping[orig_val] == enc_val, \
                f"Encoding of '{orig_val}' is inconsistent: " \
                f"expected {mapping[orig_val]}, got {enc_val}"

    def test_original_dataframe_not_modified(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        The encode_categoricals() method should work on a COPY
        of the input DataFrame and NOT modify the original.

        This is a "defensive programming" test. If we modify
        the original DataFrame, it could cause subtle bugs
        elsewhere in the pipeline.
        """
        # Store original values before encoding
        original_neighborhood = sample_raw_dataframe[
            'neighborhood_type'
        ].copy()

        # Run encoding
        preprocessor.encode_categoricals(sample_raw_dataframe)

        # Original should be unchanged
        pd.testing.assert_series_equal(
            original_neighborhood,
            sample_raw_dataframe['neighborhood_type'],
            obj="Original DataFrame should not be modified by encode_categoricals()"
        )

    def test_all_three_neighborhood_categories_encoded(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        Ensure the encoder learned ALL three neighborhood categories:
        Urban, Suburban, and Rural.

        If the random sample happens to miss one category,
        this test catches it before it causes prediction errors.
        """
        # Force all three categories to be present
        sample_raw_dataframe = sample_raw_dataframe.copy()
        sample_raw_dataframe.loc[0, 'neighborhood_type'] = 'Urban'
        sample_raw_dataframe.loc[1, 'neighborhood_type'] = 'Suburban'
        sample_raw_dataframe.loc[2, 'neighborhood_type'] = 'Rural'

        preprocessor.encode_categoricals(sample_raw_dataframe)

        encoder    = preprocessor.label_encoders['neighborhood_type']
        categories = list(encoder.classes_)

        assert 'Urban'    in categories, "Urban should be a known category"
        assert 'Suburban' in categories, "Suburban should be a known category"
        assert 'Rural'    in categories, "Rural should be a known category"


# =============================================
# TEST CLASS 3: Feature/Target Split Tests
# Verify X and y are separated correctly
# =============================================

class TestSplitFeaturesTarget:
    """Tests for the split_features_target() method."""

    def test_returns_two_objects(
        self, preprocessor_with_encoded_data
    ):
        """
        split_features_target() should return exactly
        two objects: X (features) and y (target).
        """
        preprocessor, df_encoded = preprocessor_with_encoded_data
        result = preprocessor.split_features_target(df_encoded)

        assert len(result) == 2, \
            "split_features_target() should return (X, y)"

    def test_price_not_in_features(
        self, preprocessor_with_encoded_data
    ):
        """
        The 'price' column is our target variable (y).
        It should NOT be present in the features matrix (X).

        If price leaks into X, the model would cheat by looking
        at the answer during training (data leakage!).
        """
        preprocessor, df_encoded = preprocessor_with_encoded_data
        X, y = preprocessor.split_features_target(df_encoded)

        assert 'price' not in X.columns, \
            "'price' column must NOT be in features (X) - prevents data leakage!"

    def test_target_is_price_column(
        self, preprocessor_with_encoded_data
    ):
        """
        The target (y) should contain exactly the price values
        from the original DataFrame, in the same order.
        """
        preprocessor, df_encoded = preprocessor_with_encoded_data
        X, y = preprocessor.split_features_target(df_encoded)

        pd.testing.assert_series_equal(
            y.reset_index(drop=True),
            df_encoded['price'].reset_index(drop=True),
            obj="Target (y) should equal the 'price' column"
        )

    def test_features_shape_is_correct(
        self, preprocessor_with_encoded_data
    ):
        """
        X should have:
        - Same number of rows as the original DataFrame
        - One fewer column than the original (price is removed)
        """
        preprocessor, df_encoded = preprocessor_with_encoded_data
        X, y = preprocessor.split_features_target(df_encoded)

        expected_rows = len(df_encoded)
        expected_cols = len(df_encoded.columns) - 1  # minus 'price'

        assert X.shape == (expected_rows, expected_cols), \
            f"Expected X shape ({expected_rows}, {expected_cols}), " \
            f"got {X.shape}"

    def test_custom_target_column(
        self, preprocessor_with_encoded_data
    ):
        """
        The method should support different target column names,
        not just 'price'. This makes the class reusable for
        other datasets with different target column names.
        """
        preprocessor, df_encoded = preprocessor_with_encoded_data

        # Rename 'price' to 'house_value' to test flexibility
        df_renamed = df_encoded.rename(columns={'price': 'house_value'})
        X, y = preprocessor.split_features_target(
            df_renamed,
            target_column='house_value'
        )

        assert 'house_value' not in X.columns, \
            "Custom target column should be removed from X"

        assert y.name == 'house_value', \
            "y should be the 'house_value' Series"


# =============================================
# TEST CLASS 4: Train/Test Split Tests
# Verify the 80/20 split works correctly
# =============================================

class TestSplitTrainTest:
    """Tests for the split_train_test() method."""

    @pytest.fixture
    def X_y(self, preprocessor_with_encoded_data):
        """
        Helper fixture to produce X and y from encoded data.
        Used by multiple tests in this class.
        """
        preprocessor, df_encoded = preprocessor_with_encoded_data
        X, y = preprocessor.split_features_target(df_encoded)
        return preprocessor, X, y

    def test_returns_four_objects(self, X_y):
        """
        split_train_test() should return exactly 4 objects:
        X_train, X_test, y_train, y_test
        """
        preprocessor, X, y = X_y
        result = preprocessor.split_train_test(X, y)

        assert len(result) == 4, \
            "split_train_test() should return (X_train, X_test, y_train, y_test)"

    def test_train_test_sizes_are_correct(self, X_y):
        """
        With test_size=0.2 and 50 houses:
        - Training set should have 40 houses (80%)
        - Test set should have 10 houses (20%)

        We use pytest.approx() to handle potential rounding
        when the split isn't perfectly divisible.
        """
        preprocessor, X, y = X_y
        X_train, X_test, y_train, y_test = \
            preprocessor.split_train_test(X, y)

        total     = len(X)
        train_pct = len(X_train) / total
        test_pct  = len(X_test)  / total

        # Allow 5% tolerance for rounding differences
        assert train_pct == pytest.approx(0.8, abs=0.05), \
            f"Training set should be ~80%, got {train_pct*100:.1f}%"

        assert test_pct == pytest.approx(0.2, abs=0.05), \
            f"Test set should be ~20%, got {test_pct*100:.1f}%"

    def test_no_data_is_lost_in_split(self, X_y):
        """
        After splitting, the TOTAL number of rows in train + test
        must equal the original dataset size.

        This ensures no data is accidentally dropped during splitting.
        """
        preprocessor, X, y = X_y
        X_train, X_test, y_train, y_test = \
            preprocessor.split_train_test(X, y)

        total_after = len(X_train) + len(X_test)

        assert total_after == len(X), \
            f"Data lost during split! " \
            f"Original: {len(X)}, After split: {total_after}"

    def test_no_overlap_between_train_and_test(self, X_y):
        """
        CRITICAL TEST: Training and test indices must NOT overlap.

        If the same house appears in both training and test sets,
        the model "cheats" by memorizing it - this is called
        data leakage and gives falsely optimistic results.
        """
        preprocessor, X, y = X_y
        X_train, X_test, y_train, y_test = \
            preprocessor.split_train_test(X, y)

        train_indices = set(X_train.index)
        test_indices  = set(X_test.index)

        # The intersection of train and test indices must be empty
        overlap = train_indices.intersection(test_indices)

        assert len(overlap) == 0, \
            f"Data leakage! {len(overlap)} houses appear in BOTH " \
            f"training and test sets: {overlap}"

    def test_feature_columns_same_in_train_and_test(self, X_y):
        """
        X_train and X_test must have IDENTICAL column names
        in the SAME order. If columns differ, the model will
        receive unexpected input during evaluation.
        """
        preprocessor, X, y = X_y
        X_train, X_test, y_train, y_test = \
            preprocessor.split_train_test(X, y)

        assert list(X_train.columns) == list(X_test.columns), \
            "X_train and X_test must have the same columns in the same order"

    def test_split_is_reproducible_with_same_seed(
        self, preprocessor_with_encoded_data
    ):
        """
        Running the split TWICE with the same random_seed=42
        must produce IDENTICAL results.

        This is essential for reproducible experiments - two 
        team members running the same code must get the same split.
        """
        preprocessor, df_encoded = preprocessor_with_encoded_data
        X, y = preprocessor.split_features_target(df_encoded)

        # Run the split twice
        X_train_1, X_test_1, _, _ = preprocessor.split_train_test(X, y)
        X_train_2, X_test_2, _, _ = preprocessor.split_train_test(X, y)

        pd.testing.assert_frame_equal(
            X_train_1.reset_index(drop=True),
            X_train_2.reset_index(drop=True),
            obj="Train split should be identical with same random seed"
        )

        pd.testing.assert_frame_equal(
            X_test_1.reset_index(drop=True),
            X_test_2.reset_index(drop=True),
            obj="Test split should be identical with same random seed"
        )

    def test_y_train_and_x_train_same_length(self, X_y):
        """
        X_train and y_train must have the SAME number of rows.
        A mismatch would cause the model to associate the wrong
        price with the wrong house features.
        """
        preprocessor, X, y = X_y
        X_train, X_test, y_train, y_test = \
            preprocessor.split_train_test(X, y)

        assert len(X_train) == len(y_train), \
            f"X_train ({len(X_train)}) and y_train ({len(y_train)}) " \
            f"must have the same number of rows"

        assert len(X_test) == len(y_test), \
            f"X_test ({len(X_test)}) and y_test ({len(y_test)}) " \
            f"must have the same number of rows"


# =============================================
# TEST CLASS 5: Full Pipeline Tests
# Tests for the master preprocess() method
# =============================================

class TestPreprocessPipeline:
    """Tests for the complete preprocess() pipeline method."""

    def test_preprocess_returns_five_objects(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        The preprocess() method orchestrates all steps and should
        return exactly 5 objects:
        (X_train, X_test, y_train, y_test, df_processed)
        """
        result = preprocessor.preprocess(sample_raw_dataframe)

        assert len(result) == 5, \
            "preprocess() should return " \
            "(X_train, X_test, y_train, y_test, df_processed)"

    def test_preprocess_output_types(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        Verify each returned object is the correct type.
        X_train, X_test = DataFrames (2D table of features)
        y_train, y_test = Series (1D list of prices)
        df_processed    = DataFrame (full encoded dataset)
        """
        X_train, X_test, y_train, y_test, df_processed = \
            preprocessor.preprocess(sample_raw_dataframe)

        assert isinstance(X_train,      pd.DataFrame), \
            "X_train should be a pd.DataFrame"
        assert isinstance(X_test,       pd.DataFrame), \
            "X_test should be a pd.DataFrame"
        assert isinstance(y_train,      pd.Series),    \
            "y_train should be a pd.Series"
        assert isinstance(y_test,       pd.Series),    \
            "y_test should be a pd.Series"
        assert isinstance(df_processed, pd.DataFrame), \
            "df_processed should be a pd.DataFrame"

    def test_no_text_columns_in_processed_output(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        After preprocessing, df_processed must contain
        ZERO text (object dtype) columns.
        All text must be encoded to numbers.
        """
        _, _, _, _, df_processed = \
            preprocessor.preprocess(sample_raw_dataframe)

        text_columns = df_processed.select_dtypes(
            include=['object']
        ).columns.tolist()

        assert len(text_columns) == 0, \
            f"These columns still contain text after preprocessing: " \
            f"{text_columns}"

    def test_label_encoders_populated_after_full_pipeline(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        After running the full pipeline, label_encoders must
        contain the fitted encoder for 'neighborhood_type'.
        These are needed by the Predictor class later.
        """
        preprocessor.preprocess(sample_raw_dataframe)

        assert 'neighborhood_type' in preprocessor.label_encoders, \
            "label_encoders must contain 'neighborhood_type' " \
            "after running the full pipeline"


# =============================================
# TEST CLASS 6: Save and Load Encoder Tests
# Verify encoders can be persisted to disk
# =============================================

class TestSaveLoadEncoders:
    """Tests for save_encoders() and load_encoders() methods."""

    def test_save_encoders_creates_file(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        save_encoders() should create a file at the given path.
        We use tempfile to create a safe temporary directory 
        that is automatically cleaned up after the test.
        """
        # Run encoding to populate label_encoders
        preprocessor.encode_categoricals(sample_raw_dataframe)

        # Use a temporary directory so we don't litter
        # the real project folders with test files
        with tempfile.TemporaryDirectory() as tmpdir:
            encoder_path = os.path.join(tmpdir, "test_encoders.pkl")
            preprocessor.save_encoders(encoder_path)

            assert os.path.exists(encoder_path), \
                f"Encoder file was not created at: {encoder_path}"

    def test_load_encoders_restores_correctly(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        After saving and loading encoders, the loaded encoder
        should produce IDENTICAL results to the original.

        This is critical: if the encoder changes after saving
        and loading, predictions on new data will be wrong.
        """
        # Encode data and save the encoders
        df_encoded_original = preprocessor.encode_categoricals(
            sample_raw_dataframe
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            encoder_path = os.path.join(tmpdir, "test_encoders.pkl")
            preprocessor.save_encoders(encoder_path)

            # Create a BRAND NEW preprocessor (simulating a new session)
            new_preprocessor = DataPreprocessor(TEST_CONFIG)
            new_preprocessor.load_encoders(encoder_path)

            # Use the loaded encoder to encode the same data again
            df_encoded_loaded = new_preprocessor.encode_categoricals(
                sample_raw_dataframe
            )

            # Both encoded DataFrames should be identical
            pd.testing.assert_frame_equal(
                df_encoded_original.reset_index(drop=True),
                df_encoded_loaded.reset_index(drop=True),
                obj="Encoding results must be identical after "
                    "save/load of encoders"
            )

    def test_loaded_encoder_has_correct_categories(
        self, preprocessor, sample_raw_dataframe
    ):
        """
        After loading, the encoder should know about all
        three neighborhood categories: Urban, Suburban, Rural.
        """
        # Ensure all three categories are present in the data
        sample_raw_dataframe = sample_raw_dataframe.copy()
        sample_raw_dataframe.loc[0, 'neighborhood_type'] = 'Urban'
        sample_raw_dataframe.loc[1, 'neighborhood_type'] = 'Suburban'
        sample_raw_dataframe.loc[2, 'neighborhood_type'] = 'Rural'

        preprocessor.encode_categoricals(sample_raw_dataframe)

        with tempfile.TemporaryDirectory() as tmpdir:
            encoder_path = os.path.join(tmpdir, "test_encoders.pkl")
            preprocessor.save_encoders(encoder_path)

            new_preprocessor = DataPreprocessor(TEST_CONFIG)
            new_preprocessor.load_encoders(encoder_path)

            loaded_encoder = new_preprocessor.label_encoders[
                'neighborhood_type'
            ]
            loaded_categories = list(loaded_encoder.classes_)

            assert 'Urban'    in loaded_categories
            assert 'Suburban' in loaded_categories
            assert 'Rural'    in loaded_categories


# =============================================
# TEST CLASS 7: Edge Case Tests
# Verify graceful handling of unusual situations
# =============================================

class TestEdgeCases:
    """Tests for edge cases and unusual inputs."""

    def test_encoding_dataframe_with_no_categorical_columns(
        self, preprocessor
    ):
        """
        If the input DataFrame has NO text columns (all numeric),
        encode_categoricals() should return it unchanged and 
        not crash.
        """
        df_all_numeric = pd.DataFrame({
            'size_sqft': [1000, 2000, 3000],
            'bedrooms' : [2, 3, 4],
            'price'    : [200000, 350000, 500000]
        })

        result = preprocessor.encode_categoricals(df_all_numeric)

        # Shape should be unchanged
        assert result.shape == df_all_numeric.shape, \
            "Shape should not change for a fully-numeric DataFrame"

        # No encoders should be created (nothing to encode)
        assert len(preprocessor.label_encoders) == 0, \
            "No encoders should be created for all-numeric data"

    def test_split_with_single_house(self, preprocessor):
        """
        Splitting should not crash when given very small datasets.
        (This tests robustness for unusual edge cases.)
        """
        df_tiny = pd.DataFrame({
            'size_sqft'         : [2000],
            'bedrooms'          : [3],
            'house_age'         : [10],
            'neighborhood_score': [7],
            'has_garage'        : [1],
            'neighborhood_type' : [1],   # Already encoded
            'price'             : [350000]
        })

        X, y = preprocessor.split_features_target(df_tiny)

        # With 1 row, result should have 1 row and 6 features
        assert X.shape[0] == 1
        assert X.shape[1] == 6   # All columns except 'price'
        assert len(y) == 1

    def test_all_same_neighborhood_type(
        self, preprocessor
    ):
        """
        If every house has the same neighborhood type (all 'Urban'),
        encoding should still work and produce all-zero values
        (since there's only one category, it maps to 0).
        """
        n = 20
        df_same_type = pd.DataFrame({
            'size_sqft'         : np.random.randint(800, 4000, n),
            'bedrooms'          : np.random.randint(1, 6, n),
            'house_age'         : np.random.randint(0, 50, n),
            'neighborhood_score': np.random.randint(1, 10, n),
            'has_garage'        : np.random.choice([0, 1], n),
            'neighborhood_type' : ['Urban'] * n,  # All the same!
            'price'             : np.random.uniform(200000, 600000, n)
        })

        # This should not raise any errors
        result = preprocessor.encode_categoricals(df_same_type)

        # All values should encode to 0 (only one category known)
        assert (result['neighborhood_type'] == 0).all(), \
            "Single-category encoding should produce all zeros"
