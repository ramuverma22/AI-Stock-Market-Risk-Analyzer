import pytest
import pandas as pd
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import load_csv, load_yahoo, load_data, REQUIRED


class TestLoadCsv:
    """Test suite for CSV data loading functionality"""

    def create_valid_csv(self, tmp_path):
        """Helper to create a valid test CSV file"""
        df = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "Open": [100.0, 101.0, 102.0],
            "High": [102.0, 103.0, 104.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [101.0, 102.0, 103.0],
            "Volume": [1000000, 1100000, 1200000]
        })

        csv_path = tmp_path / "test_data.csv"
        df.to_csv(csv_path, index=False)

        return csv_path

    def test_load_valid_csv(self, tmp_path):
        """Test loading a valid CSV file"""

        csv_path = self.create_valid_csv(tmp_path)
        df = load_csv(str(csv_path))

        assert len(df) == 3
        assert list(df.columns) == REQUIRED

        # Compatible with modern Pandas datetime resolutions
        assert pd.api.types.is_datetime64_any_dtype(df["Date"])

        assert all(
            pd.api.types.is_numeric_dtype(df[col])
            for col in REQUIRED[1:]
        )

    def test_csv_missing_columns(self, tmp_path):
        """Test error handling for missing required columns"""

        df = pd.DataFrame({
            "Date": ["2024-01-01"],
            "Open": [100.0],
            "High": [102.0]
        })

        csv_path = tmp_path / "incomplete.csv"
        df.to_csv(csv_path, index=False)

        with pytest.raises(ValueError, match="CSV is missing columns"):
            load_csv(str(csv_path))

    def test_csv_column_title_case(self, tmp_path):
        """Test that CSV columns are converted to title case"""

        df = pd.DataFrame({
            "date": ["2024-01-01"],
            "open": [100.0],
            "high": [102.0],
            "low": [99.0],
            "close": [101.0],
            "volume": [1000000]
        })

        csv_path = tmp_path / "lowercase.csv"
        df.to_csv(csv_path, index=False)

        result = load_csv(str(csv_path))

        assert list(result.columns) == REQUIRED

    def test_csv_removes_na_values(self, tmp_path):
        """Test that rows with NaN values are removed"""

        df = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "Open": [100.0, None, 102.0],
            "High": [102.0, 103.0, 104.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [101.0, 102.0, 103.0],
            "Volume": [1000000, 1100000, 1200000]
        })

        csv_path = tmp_path / "with_na.csv"
        df.to_csv(csv_path, index=False)

        result = load_csv(str(csv_path))

        assert len(result) == 2
        assert result["Open"].notna().all()

    def test_csv_removes_duplicates(self, tmp_path):
        """Test that duplicate dates are removed"""

        df = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-01", "2024-01-02"],
            "Open": [100.0, 100.5, 101.0],
            "High": [102.0, 102.5, 103.0],
            "Low": [99.0, 99.5, 100.0],
            "Close": [101.0, 101.5, 102.0],
            "Volume": [1000000, 1050000, 1100000]
        })

        csv_path = tmp_path / "duplicates.csv"
        df.to_csv(csv_path, index=False)

        result = load_csv(str(csv_path))

        assert len(result) == 2
        assert result["Date"].is_unique

    def test_csv_sorted_by_date(self, tmp_path):
        """Test that data is sorted by date"""

        df = pd.DataFrame({
            "Date": ["2024-01-03", "2024-01-01", "2024-01-02"],
            "Open": [102.0, 100.0, 101.0],
            "High": [104.0, 102.0, 103.0],
            "Low": [101.0, 99.0, 100.0],
            "Close": [103.0, 101.0, 102.0],
            "Volume": [1200000, 1000000, 1100000]
        })

        csv_path = tmp_path / "unsorted.csv"
        df.to_csv(csv_path, index=False)

        result = load_csv(str(csv_path))

        assert result["Date"].is_monotonic_increasing

    def test_csv_invalid_numeric_values(self, tmp_path):
        """Test handling of non-numeric values"""

        df = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02"],
            "Open": [100.0, "invalid"],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [1000000, 1100000]
        })

        csv_path = tmp_path / "invalid_numeric.csv"
        df.to_csv(csv_path, index=False)

        result = load_csv(str(csv_path))

        assert len(result) == 1


class TestLoadYahoo:
    """Test suite for Yahoo Finance data loading"""

    @pytest.mark.skip(reason="Requires internet connection")
    def test_load_yahoo_valid_ticker(self):
        """Test loading data for a valid ticker"""

        df = load_yahoo("AAPL", period="1mo")

        assert len(df) > 0
        assert list(df.columns) == REQUIRED
        assert pd.api.types.is_datetime64_any_dtype(df["Date"])

    def test_load_yahoo_invalid_ticker(self):
        """Test error handling for invalid ticker"""

        with pytest.raises(
            ValueError,
            match="No Yahoo Finance data returned"
        ):
            load_yahoo(
                "INVALID_TICKER_XYZ",
                period="1y"
            )

    @pytest.mark.skip(reason="Requires internet connection")
    def test_load_yahoo_period_parameter(self):
        """Test different period parameters"""

        df_1mo = load_yahoo("AAPL", period="1mo")
        df_3mo = load_yahoo("AAPL", period="3mo")

        assert len(df_1mo) <= len(df_3mo)


class TestLoadData:
    """Test suite for main load_data function"""

    def create_valid_csv(self, tmp_path):
        """Helper to create a valid test CSV file"""

        df = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02"],
            "Open": [100.0, 101.0],
            "High": [102.0, 103.0],
            "Low": [99.0, 100.0],
            "Close": [101.0, 102.0],
            "Volume": [1000000, 1100000]
        })

        csv_path = tmp_path / "test_data.csv"
        df.to_csv(csv_path, index=False)

        return csv_path

    def test_load_data_from_csv(self, tmp_path):
        """Test load_data with CSV source"""

        csv_path = self.create_valid_csv(tmp_path)

        df = load_data(
            "CSV",
            None,
            None,
            str(csv_path)
        )

        assert len(df) == 2
        assert list(df.columns) == REQUIRED

    @pytest.mark.skip(reason="Requires internet connection")
    def test_load_data_from_yahoo(self):
        """Test load_data with Yahoo Finance source"""

        df = load_data(
            "Yahoo Finance",
            "AAPL",
            "1mo",
            None
        )

        assert len(df) > 0
        assert list(df.columns) == REQUIRED

    def test_load_data_invalid_csv_path(self):
        """Test error handling for non-existent CSV file"""

        with pytest.raises(FileNotFoundError):
            load_data(
                "CSV",
                None,
                None,
                "/invalid/path/data.csv"
            )


class TestDataValidation:
    """Test data validation and integrity"""

    def create_valid_csv(self, tmp_path):
        """Helper to create a valid test CSV file"""

        df = pd.DataFrame({
            "Date": ["2024-01-01", "2024-01-02", "2024-01-03"],
            "Open": [100.0, 101.0, 102.0],
            "High": [102.0, 103.0, 104.0],
            "Low": [99.0, 100.0, 101.0],
            "Close": [101.0, 102.0, 103.0],
            "Volume": [1000000, 1100000, 1200000]
        })

        csv_path = tmp_path / "test_data.csv"
        df.to_csv(csv_path, index=False)

        return csv_path

    def test_high_low_close_relationships(self, tmp_path):
        """Test OHLC relationships"""

        csv_path = self.create_valid_csv(tmp_path)
        df = load_csv(str(csv_path))

        assert (df["High"] >= df["Low"]).all()
        assert (df["High"] >= df["Close"]).all()
        assert (df["Close"] >= df["Low"]).all()

    def test_positive_volume(self, tmp_path):
        """Test that volume values are positive"""

        csv_path = self.create_valid_csv(tmp_path)
        df = load_csv(str(csv_path))

        assert (df["Volume"] > 0).all()

    def test_no_empty_dataframe(self, tmp_path):
        """Test that result is not empty"""

        csv_path = self.create_valid_csv(tmp_path)
        df = load_csv(str(csv_path))

        assert len(df) > 0
        assert df.shape[1] == len(REQUIRED)