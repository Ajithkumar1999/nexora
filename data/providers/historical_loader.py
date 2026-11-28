"""
Historical Data Loader for NIFTY 5-minute candles.

Supports:
- yfinance API with timezone normalization
- CSV import for demo data
- Duplicate removal and validation
- Missing candle detection
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pytz
import os
import logging

logger = logging.getLogger(__name__)


class NiftyDataProvider:
    """Provides historical NIFTY 5-minute data with proper timezone handling."""
    
    def __init__(self, start_date=None, end_date=None, capital=100000.0):
        self.start_date = start_date
        self.end_date = end_date
        self.capital = capital
        self.timezone = pytz.timezone('Asia/Kolkata')
        
    def fetch_yfinance(self, period="6mo"):
        """Fetch NIFTY 5m data from yfinance.
        
        Note: yfinance uses NSE symbols. NIFTY 50 is typically ^NSEI or NIFTY50.NS
        """
        try:
            # Try NIFTY 50 index
            ticker = yf.Ticker("^NSEI")
            data = ticker.history(period=period, interval="5m")
            
            if data.empty:
                # Try NIFTY50.NS
                ticker = yf.Ticker("NIFTY50.NS")
                data = ticker.history(period=period, interval="5m")
            
            if data.empty:
                logger.warning("No data found from yfinance, returning empty dataset")
                return pd.DataFrame()
                
            # Rename columns to lowercase for consistency
            data.columns = [col.lower() for col in data.columns]
            
            # Ensure we have the required columns
            required = ['open', 'high', 'low', 'close', 'volume']
            for col in required:
                if col not in data.columns:
                    logger.error(f"Missing column: {col}")
                    return pd.DataFrame()
                    
            # Normalize timezone to Asia/Kolkata
            data = self._normalize_timezone(data)
            
            # Remove duplicates
            data = data[~data.index.duplicated(keep='first')]
            
            # Sort by index
            data = data.sort_index()
            
            logger.info(f"Fetched {len(data)} candles from yfinance")
            return data
            
        except Exception as e:
            logger.error(f"Error fetching yfinance data: {e}")
            return pd.DataFrame()
    
    def _normalize_timezone(self, data):
        """Normalize timezone to Asia/Kolkata (UTC+5:30)."""
        if data.index.tz is None:
            # No timezone info, assume UTC and convert
            data.index = data.index.tz_localize('UTC').tz_convert(self.timezone)
        else:
            data.index = data.index.tz_convert(self.timezone)
        return data
    
    def load_demo_data(self, filename="nifty_demo_5m.csv"):
        """Load demo data from CSV file.
        
        Demo data is labeled as such and should not be presented as real NIFTY data.
        """
        filepath = os.path.join(os.path.dirname(__file__), '..', '..', 'datasets', filename)
        if os.path.exists(filepath):
            data = pd.read_csv(filepath, parse_dates=['timestamp'])
            data.set_index('timestamp', inplace=True)
            data.columns = [col.lower() for col in data.columns]
            data = self._normalize_timezone(data)
            data = data[~data.index.duplicated(keep='first')]
            data = data.sort_index()
            logger.info(f"Loaded {len(data)} demo candles from {filepath}")
            return data
        else:
            logger.warning(f"Demo data file not found: {filepath}")
            return pd.DataFrame()
    
    def validate_data(self, data):
        """Validate data quality.
        
        Checks:
        - No null OHLC values
        - High >= Low, High >= Open, High >= Close
        - Low <= Open, Low <= Close
        - Volume >= 0
        - No infinite prices
        """
        if data.empty:
            return False, "Data is empty"
        
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in data.columns:
                return False, f"Missing column: {col}"
        
        # Check for null values
        if data[['open', 'high', 'low', 'close']].isnull().any().any():
            return False, "Null values found in OHLC data"
        
        # Validate OHLC relationships
        invalid_ohlc = (
            (data['high'] < data['low']) |
            (data['high'] < data['open']) |
            (data['high'] < data['close']) |
            (data['low'] > data['open']) |
            (data['low'] > data['close'])
        )
        if invalid_ohlc.any():
            logger.warning(f"Found {invalid_ohlc.sum()} candles with invalid OHLC relationships")
        
        # Check for negative volume
        if (data['volume'] < 0).any():
            return False, "Negative volume found in data"
        
        # Check for infinite prices
        if np.isinf(data[['open', 'high', 'low', 'close']]).any().any():
            return False, "Infinite prices found in data"
        
        return True, "Data quality check passed"
    
    def detect_missing_candles(self, data, expected_minutes_per_candle=5):
        """Detect missing candles in the dataset.
        
        Returns:
        - Number of expected candles based on time range
        - Number of actual candles
        - Gaps detected
        """
        if data.empty or len(data) < 2:
            return 0, 0, 0
        
        # Calculate time differences between consecutive candles
        timestamps = data.index
        if len(timestamps) < 2:
            return len(data), len(data), 0
        
        time_diffs = timestamps.to_series().diff().dropna()
        
        # Expected diff for 5-min candles (in minutes)
        expected_diff_min = 5
        
        gaps = 0
        for diff in time_diffs.dropna():
            diff_minutes = diff.total_seconds() / 60.0
            if abs(diff_minutes - expected_diff_min) > 1:  # Allow 1 minute tolerance
                gaps += 1
        
        actual_count = len(data)
        expected_count = len(data) + gaps  # rough estimate
        
        return actual_count, expected_count, gaps


class DataPreprocessor:
    """Preprocesses and enriches raw market data."""
    
    def __init__(self, timezone='Asia/Kolkata'):
        self.timezone = pytz.timezone(timezone)
        
    def add_quarter_hour(self, data):
        """Add quarter-hour alignment flags."""
        # Convert index to local time and determine quarter hour
        if data.index.tz is None:
            local_time = data.index.tz_localize('UTC').tz_convert(self.timezone)
        else:
            local_time = data.index.tz_convert(self.timezone)
        
        # Quarter hour marker (0, 15, 30, 45 minutes)
        data['quarter_hour'] = (local_time.minute // 15) * 15
        data['hour_of_day'] = local_time.hour
        data['minute_of_day'] = local_time.minute
        
        return data
    
    def filter_trading_hours(self, data, start_time='09:30', end_time='14:30'):
        """Filter data to trading hours only.
        
        NSE trading hours: 9:15 AM to 3:30 PM, but we use 9:30 AM to 2:30 PM for intraday.
        """
        if data.empty:
            return data
        
        # Get hour minute from index
        if data.index.tz is None:
            local_time = data.index.tz_localize('UTC').tz_convert(self.timezone)
        else:
            local_time = data.index.tz_convert(self.timezone)
        
        # Create time mask
        time_str = local_time.strftime('%H:%M')
        mask = (time_str >= start_time) & (time_str <= end_time)
        
        filtered = data[mask].copy()
        removed = len(data) - len(filtered)
        
        if removed > 0:
            logger.info(f"Filtered out {removed} candles outside trading hours")
        
        return filtered
    
    def add_previous_day_levels(self, data):
        """Add previous day's high, low, and open levels."""
        if data.empty:
            return data
        
        # Group by date to find previous day levels
        dates = data.index.date
        prev_high = {}
        prev_low = {}
        prev_open = {}
        
        for i in range(1, len(dates)):
            current_date = dates[i]
            prev_date = dates[i-1]
            prev_high[current_date] = data.iloc[i]['high']
            prev_low[current_date] = data.iloc[i]['low']
            prev_open[current_date] = data.iloc[i]['open']
        
        # Map levels to each row
        data['prev_day_high'] = data.index.date.map(prev_high)
        data['prev_day_low'] = data.index.date.map(prev_low)
        data['prev_day_open'] = data.index.date.map(prev_open)
        
        return data
    
    def add_opening_range(self, data, range_end='10:30', window_minutes=60):
        """Add opening range high, low, and breakout detection.
        
        Opening range: first 60 minutes of trading (9:30 to 10:30)
        """
        if data.empty:
            return data
        
        # Find the opening range window
        # We'll identify candles within the OR window
        or_high = -np.inf
        or_low = np.inf
        or_breakout_high = -np.inf
        or_breakdown_low = np.inf
        
        or_data = data.copy()
        or_data['time_str'] = data.index.strftime('%H:%M')
        
        # Calculate OR high/low from first `window_minutes` minutes
        or_mask = data['time_str'].apply(
            lambda t: t >= '09:30' and t <= range_end
        )
        
        if or_mask.any():
            or_subset = data[or_mask]
            or_high = or_subset['high'].max()
            or_low = or_subset['low'].min()
        
        data['opening_range_high'] = or_high
        data['opening_range_low'] = or_low
        data['opening_range'] = or_high - or_low
        
        # Detect OR breakout/breakdown
        data['or_breakout'] = (data['high'] > or_high) & or_mask
        data['or_breakdown'] = (data['low'] < or_low) & or_mask
        
        return data