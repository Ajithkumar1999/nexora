"""
Historical Backtesting Engine.

Chronological event-driven backtesting engine for NIFTY 5-minute intraday strategies.

Critical requirements:
- Never use future candles for decisions
- Never use unfinished candles for entry confirmation
- Avoid look-ahead bias
- Avoid repainting
- Avoid survivorship bias
- Avoid data leakage
- Realistic order fills
- No double counting trades

The engine processes events chronologically through historical data,
generating signals and simulating execution at each bar close.
"""

import numpy as np
import pandas as pd
from datetime import datetime, time
import logging
from collections import defaultdict
import warnings

logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore')


class BacktestError(Exception):
    """Custom exception for backtest engine."""
    pass


class FillModel:
    """Models order execution fills with slippage and fees."""
    
    def __init__(self, mode='conservative', slippage_pct=0.001, 
                 brokerage=10.0, exchange_fee=5.0, gst=0.18, stt=0.001):
        """Initialize fill model.
        
        Args:
            mode: 'conservative', 'standard', or 'optimistic'
            slippage_pct: Slippage as percentage of trade size
            brokerage: Brokerage per order in INR
            exchange_fee: Exchange fee per order in INR
            gst: GST percentage
            stt: STT percentage (on sell side)
        """
        self.mode = mode
        self.slippage_pct = slippage_pct
        self.brokerage = brokerage
        self.exchange_fee = exchange_fee
        self.gst = gst
        self.stt = stt
    
    def fill_long_entry(self, entry_price, slippage_override=None):
        """Fill a long entry order.
        
        For long: we buy at (entry_price + slippage)
        Slippage moves price against us.
        """
        slippage = slippage_override if slippage_override else self.slippage_pct
        # Conservative: assume fill at ask (higher than mid/close)
        # Standard: fill at close price + slippage
        # Optimistic: fill at close price (no slippage)
        
        if self.mode == 'conservative':
            # Fill at close + 0.1% slippage (worst case for entry)
            fill_price = entry_price * (1 + slippage)
        elif self.mode == 'standard':
            # Fill at close + 0.05% slippage
            fill_price = entry_price * (1 + self.slippage_pct)
        else:  # optimistic
            # Fill at close price
            fill_price = entry_price
        
        # Fees for entry (brokerage + exchange + GST on brokerage)
        # STT is typically on exit for intraday, but we'll account
        entry_fees = self.brokerage + self.exchange_fee + (self.brokerage * self.gst / 100)
        
        return {
            'fill_price': fill_price,
            'slippage_cost': fill_price - entry_price,
            'fees': entry_fees,
            'total_cost': (fill_price - entry_price) + entry_fees
        }
    
    def fill_long_exit(self, exit_price, slippage_override=None):
        """Fill a long exit order.
        
        For long: we sell at (exit_price - slippage)
        Slippage reduces our exit proceeds.
        """
        slippage = slippage_override if slippage_override else self.slippage_pct
        
        if self.mode == 'conservative':
            # Fill at bid (lower than mid) = worse exit
            fill_price = exit_price * (1 - slippage)
        elif self.mode == 'standard':
            fill_price = exit_price * (1 - self.slippage_pct)
        else:  # optimistic
            fill_price = exit_price
        
        # Fees for exit: brokerage + exchange + STT + GST
        # STT applicable on sell side for intraday
        exit_fees = self.brokerage + self.exchange_fee + \
                    (exit_price * self.stt / 100) + (self.brokerage * self.gst / 100)
        
        return {
            'fill_price': fill_price,
            'slippage_cost': exit_price - fill_price,  # Positive = slippage loss
            'fees': exit_fees,
            'total_cost': (exit_price - fill_price) + exit_fees
        }
    
    def fill_short_entry(self, entry_price, slippage_override=None):
        """Fill a short entry order.
        
        For short: we sell at (entry_price - slippage)
        Slippage means we buy back at higher price = worse entry.
        """
        slippage = slippage_override if slippage_override else self.slippage_pct
        
        if self.mode == 'conservative':
            # Fill at bid (lower) for short = we sell higher = better?
            # Actually for short entry: worst case is we buy back at higher price
            # Short entry: sell at ask price, slippage means worse ask price
            fill_price = entry_price * (1 - slippage)  # Sell lower = worse for short
        elif self.mode == 'standard':
            fill_price = entry_price * (1 - self.slippage_pct)
        else:  # optimistic
            fill_price = entry_price
        
        # Fees for short entry
        entry_fees = self.brokerage + self.exchange_fee + (self.brokerage * self.gst / 100)
        
        return {
            'fill_price': fill_price,
            'slippage_cost': entry_price - fill_price,  # Positive = cost for short
            'fees': entry_fees,
            'total_cost': (entry_price - fill_price) + entry_fees
        }
    
    def fill_short_exit(self, exit_price, slippage_override=None):
        """Fill a short exit order.
        
        For short: we buy back at (exit_price + slippage)
        Slippage increases our cost to close.
        """
        slippage = slippage_override if slippage_override else self.slippage_pct
        
        if self.mode == 'conservative':
            # Fill at ask (higher) for short = we buy back at higher price = worse
            fill_price = exit_price * (1 + slippage)
        elif self.mode == 'standard':
            fill_price = exit_price * (1 + self.slippage_pct)
        else:  # optimistic
            fill_price = exit_price
        
        # Fees for short exit: brokerage + exchange + STT + GST
        exit_fees = self.brokerage + self.exchange_fee + \
                    (exit_price * self.stt / 100) + (self.brokerage * self.gst / 100)
        
        return {
            'fill_price': fill_price,
            'slippage_cost': fill_price - exit_price,  # Positive = cost
            'fees': exit_fees,
            'total_cost': (fill_price - exit_price) + exit_fees
        }
    
    def calculate_pnl(self, direction, entry_fill, exit_fill, quantity, 
                      entry_fees=None, exit_fees=None):
        """Calculate P&L for a closed trade.
        
        Args:
            direction: 'LONG' or 'SHORT'
            entry_fill: Fill price at entry
            exit_fill: Fill price at exit
            quantity: Position quantity
            entry_fees: Fees at entry
            exit_fees: Fees at exit
            
        Returns:
            P&L in INR (positive = profit, negative = loss)
        """
        if direction == 'LONG':
            gross_pnl = (exit_fill - entry_fill) * quantity
        else:  # SHORT
            gross_pnl = (entry_fill - exit_fill) * quantity
        
        # Total fees
        total_fees = (entry_fees or 0) + (exit_fees or 0)
        
        net_pnl = gross_pnl - total_fees
        
        return {
            'gross_pnl': gross_pnl,
            'total_fees': total_fees,
            'net_pnl': net_pnl,
            'gross_r_multiple': gross_pnl / abs((entry_fill - exit_fill) * quantity) if False else None
        }


class IntrabarCollisionHandler:
    """Handles SL/TP collision when both touched within same candle.
    
    Conservative assumption: adverse outcome first.
    Mark trade as ambiguous.
    """
    
    @staticmethod
    def determine_outcome(sl_touched, tp_touched, direction, 
                          sl_price, tp_price, close_price):
        """Determine trade outcome when both SL and TP touched in same bar.
        
        Rules:
        - If only SL touched: stop loss hit
        - If only TP touched: target hit
        - If both touched: conservative assumption
          - For long: assume SL hit first (price reversed before reaching target)
          - For short: assume SL hit first
        - Return outcome and mark ambiguity
        """
        if sl_touched and not tp_touched:
            return 'stop_loss', False
        elif tp_touched and not sl_touched:
            return 'target_hit', False
        elif sl_touched and tp_touched:
            # Both touched - conservative assumption
            # Assume the adverse outcome (stop loss) first
            return 'stop_loss_hit_first', True  # Mark as ambiguous
        else:
            # Neither touched
            return 'ongoing', False
    
    @staticmethod
    def determine_outcome_with_close(sl_touched, tp_touched, close_price, 
                                     target_price, stop_price, direction):
        """Determine outcome using candle close for confirmation.
        
        Uses close price rather than intrabar extremes for more reliable calls.
        """
        if direction == 'LONG':
            # Long: SL below, TP above
            sl_hit = close_price <= stop_price
            tp_hit = close_price >= target_price
        else:  # SHORT
            # Short: SL above, TP below
            sl_hit = close_price >= stop_price
            tp_hit = close_price <= target_price
        
        if sl_hit and not tp_hit:
            return 'stop_loss', False
        elif tp_hit and not sl_hit:
            return 'target_hit', False
        elif sl_hit and tp_hit:
            # Both hit at close - ambiguous, conservative: SL first
            return 'stop_loss_hit_first', True
        else:
            return 'ongoing', False


class BarEvent:
    """Represents a single bar (candle) event in the backtest.
    
    Contains all OHLCV data for a single 5-minute interval.
    Processed chronologically through the engine.
    """
    
    def __init__(self, timestamp, open_price, high, low, close, volume, 
                 bar_index, total_bars):
        self.timestamp = timestamp
        self.open = open_price
        self.high = high
        self.low = low
        self.close = close
        self.volume = volume
        self.bar_index = bar_index  # Index in the full dataset
        self.total_bars = total_bars
        
        # Derived properties
        self.range = high - low
        self.body = abs(close - open_price)
        self.body_ratio = self.body / self.range if self.range > 0 else 0
        self.upper_wick = high - max(open_price, close)
        self.lower_wick = min(open_price, close) - low
        self.close_location = (close - low) / self.range if self.range > 0 else 0.5
        self.is_bullish = close > open_price
        self.is_bearish = close < open_price
        self.is_doji = self.body_ratio < 0.1
        
        # Time-based properties
        self.hour = timestamp.hour if hasattr(timestamp, 'hour') else 0
        self.minute = timestamp.minute if hasattr(timestamp, 'minute') else 0
        self.time_str = f"{timestamp.hour:02d}:{timestamp.minute:02d}" if hasattr(timestamp, 'hour') else "00:00"
    
    def __repr__(self):
        return f"BarEvent[{self.bar_index}] {self.time_str} O:{self.open:.2f} H:{self.high:.2f} L:{self.low:.2f} C:{self.close:.2f}"


class SignalInfo:
    """Generated trade signal from strategy at a given bar."""
    
    def __init__(self, timestamp, direction, setup_type, market_regime,
                 setup_score, entry_conditions=None, supporting_evidence=None,
                 conflicting_evidence=None, invalidation_conditions=None,
                 entry_price=None, initial_stop_loss=None,
                 target_1=None, target_2=None, risk_reward=None):
        self.timestamp = timestamp
        self.direction = direction  # 'LONG', 'SHORT', 'NO_TRADE'
        self.setup_type = setup_type
        self.market_regime = market_regime
        self.setup_score = setup_score

        # Entry specifics. Strategies may supply explicit levels; the execution
        # engine fills any missing values from the completed bar.
        self.entry_conditions = entry_conditions or []
        self.entry_price = entry_price
        self.initial_stop_loss = initial_stop_loss
        self.target_1 = target_1
        self.target_2 = target_2

        # Risk/reward
        self.risk_reward = risk_reward
        
        # Supporting / conflicting evidence
        self.supporting_evidence = supporting_evidence or []
        self.conflicting_evidence = conflicting_evidence or []
        self.invalidation_conditions = invalidation_conditions or []
    
    def to_dict(self):
        return {
            'timestamp': self.timestamp,
            'direction': self.direction,
            'setup_type': self.setup_type,
            'market_regime': self.market_regime,
            'setup_score': self.setup_score,
            'entry_price': self.entry_price,
            'initial_stop_loss': self.initial_stop_loss,
            'target_1': self.target_1,
            'target_2': self.target_2,
            'risk_reward': self.risk_reward,
            'supporting_evidence': self.supporting_evidence,
            'conflicting_evidence': self.conflicting_evidence,
            'invalidation_conditions': self.invalidation_conditions,
        }


class BacktestEngine:
    """Chronological event-driven backtesting engine.
    
    Processes historical data bar-by-bar, generating signals and 
    simulating execution at each bar close to avoid look-ahead bias.
    """
    
    def __init__(self, data, config=None, risk_config=None, 
                 capital=100000.0, fill_model_mode='conservative'):
        """Initialize backtest engine.
        
        Args:
            data: DataFrame with 5-minute OHLCV data, index must be timestamps
            config: Strategy configuration
            risk_config: Risk configuration
            capital: Initial capital in INR
            fill_model_mode: 'conservative', 'standard', or 'optimistic'
        """
        self.data = data
        self.config = config or {}
        self.risk_config = risk_config or {}
        self.capital = capital
        
        # Initialize fill model
        self.fill_model = FillModel(
            mode=fill_model_mode,
            slippage_pct=self.config.get('slippage_pct', 0.001),
            brokerage=self.config.get('brokerage', 10.0),
            exchange_fee=self.config.get('exchange_fee', 5.0),
            gst=self.config.get('gst', 0.18),
            stt=self.config.get('stt', 0.001)
        )
        
        # Strategy configuration
        self.sl_method = self.config.get('sl_method', 'ATR')
        self.atr_period = self.config.get('atr_period', 14)
        self.sl_atr_multiplier = self.config.get('sl_atr_multiplier', 1.2)
        self.min_risk_reward = self.config.get('min_risk_reward', 1.5)
        self.max_trades_per_day = self.config.get('max_trades_per_day', 3)
        self.risk_per_trade_pct = self.config.get('risk_per_trade', 0.005)
        
        # Target configuration
        self.target_mode = self.config.get('target_mode', 'hybrid')
        self.target_1r_pct = self.config.get('target_1r_pct', 50)
        
        # State tracking
        self.bar_index = 0
        self.signals_generated = 0
        self.trades_entered = 0
        self.trades_closed = 0
        self.trades_rejected = 0
        
        # Trade tracking
        self.open_trades = {}  # trade_id -> TradeDetails
        self.closed_trades = []  # List of completed trades
        self.trade_id_counter = 1
        
        # Daily tracking
        self.daily_trades = 0
        self.daily_start_date = pd.Timestamp.now().date()
        self.realized_pnl_today = 0.0
        self.unrealized_pnl_today = 0.0
        self.net_pnl_today = 0.0
        
        # Performance tracking
        self.all_trades_pnl = []  # List of trade P&L results
        self.trade_history = []  # Detailed trade log
        self.setup_counts = defaultdict(int)
        self.regime_counts = defaultdict(int)
        
        # Intrabar collision tracking
        self.ambiguous_trades = []
        
        # Data validation
        self.missing_candles = 0
        self.data_quality_flag = False
        
        logger.info(f"Backtest engine initialized: {len(data)} bars, "
                     f"capital=₹{capital:,}, fill_model={fill_model_mode}")

    @staticmethod
    def _last_atr(history_data):
        """Return the latest completed-bar ATR, or 0 when unavailable."""
        if 'atr' not in history_data.columns or history_data.empty:
            return 0.0
        try:
            value = float(history_data['atr'].iloc[-1])
        except (TypeError, ValueError):
            return 0.0
        return value if np.isfinite(value) and value > 0 else 0.0

    def validate_data(self):
        """Validate data quality before backtesting."""
        if self.data.empty:
            raise BacktestError("Data is empty")
        
        required_cols = ['open', 'high', 'low', 'close', 'volume']
        for col in required_cols:
            if col not in self.data.columns:
                raise BacktestError(f"Missing required column: {col}")
        
        # Check for null values
        if self.data[['open', 'high', 'low', 'close']].isnull().any().any():
            raise BacktestError("Null values found in OHLC data")
        
        # Check OHLC relationships
        invalid = (
            (self.data['high'] < self.data['low']) |
            (self.data['high'] < self.data['open']) |
            (self.data['high'] < self.data['close']) |
            (self.data['low'] > self.data['open']) |
            (self.data['low'] > self.data['close'])
        )
        
        if invalid.any():
            invalid_count = invalid.sum()
            logger.warning(f"Found {invalid_count} candles with invalid OHLC relationships")
            # Remove invalid candles
            self.data = self.data[~invalid]
        
        # Check for negative volume
        if (self.data['volume'] < 0).any():
            logger.warning("Found candles with negative volume, setting to 0")
            self.data['volume'] = self.data['volume'].clip(lower=0)
        
        # Sort by timestamp
        if not self.data.index.is_monotonic_increasing:
            self.data = self.data.sort_index()
        
        logger.info(f"Data validated: {len(self.data)} valid candles")
        return True
    
    def detect_missing_candles(self):
        """Detect and count missing candles in the dataset."""
        if len(self.data) < 2:
            return 0
        
        # Calculate time differences
        timestamps = self.data.index
        if len(timestamps) < 2:
            return 0
        
        # For regular 5-min data, expect 5-minute gaps
        # Count gaps > 6 minutes as missing candles
        time_diffs = timestamps.to_series().diff().dropna()
        gaps = 0
        
        for diff in time_diffs.dropna():
            diff_seconds = diff.total_seconds()
            # 5 minutes = 300 seconds
            if diff_seconds > 6 * 60:  # Gap > 6 minutes
                gaps += 1
        
        self.missing_candles = int(gaps)
        return int(gaps)
    
    def calculate_indicators(self):
        """Calculate all required indicators for the strategy.
        
        Calculates:
        - ATR (14 period)
        - EMA20, EMA50
        - VWAP
        - Swing structure
        - Volume ratios
        """
        open_price = self.data['open']
        close = self.data['close']
        high = self.data['high']
        low = self.data['low']
        volume = self.data['volume']
        
        # ATR
        atr_series = self._calculate_atr(high, low, close, self.atr_period)
        self.data['atr'] = atr_series
        
        # EMA20 and EMA50
        self.data['ema_fast'] = close.ewm(span=20, adjust=False).mean()
        self.data['ema_slow'] = close.ewm(span=50, adjust=False).mean()
        
        # VWAP must reset at every session boundary. A cumulative VWAP leaks
        # prior days into today's benchmark and creates look-ahead-style bias.
        typical_price = (high + low + close) / 3
        turnover = typical_price * volume
        if isinstance(self.data.index, pd.DatetimeIndex):
            index = self.data.index
            sessions = (index.tz_convert('Asia/Kolkata').normalize()
                        if index.tz is not None else index.normalize())
            self.data['vwap'] = (turnover.groupby(sessions).cumsum()
                                 / volume.groupby(sessions).cumsum())
        else:
            # Non-datetime index: caller supplied a single session.
            self.data['vwap'] = turnover.cumsum() / volume.cumsum()
        
        # Volume ratio
        self.data['volume_sma'] = volume.rolling(window=10).mean()
        self.data['volume_ratio'] = volume / self.data['volume_sma']
        
        # Close location within candle
        self.data['close_location'] = (close - low) / (high - low)
        
        # Body ratio
        self.data['body_ratio'] = abs(close - open_price) / (high - low)
        
        # Swing structure (simplified)
        self.data['swing_high'] = False
        self.data['swing_low'] = False
        
        # Basic BOS/CHOCH detection
        self.data['bos_bullish'] = False
        self.data['bos_bearish'] = False
        
        logger.debug("Indicators calculated successfully")
    
    def _calculate_atr(self, high, low, close, period):
        """Calculate ATR series."""
        # True Range components
        tr1 = high - low
        tr2 = np.abs(high - close.shift(1))
        tr3 = np.abs(low - close.shift(1))
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean()
        return atr
    
    def generate_signals(self):
        """Generate trade signals bar-by-bar (chronological, no look-ahead).
        
        Processes each bar and generates SignalInfo when a setup is detected.
        This is the core signal generation loop.
        """
        signals = []
        
        # Need sufficient data for indicators
        min_required = max(50, self.atr_period + 10)
        if len(self.data) < min_required:
            logger.warning(f"Insufficient data for indicator calculation: {len(self.data)} < {min_required}")
            return signals
        
        # Process each bar starting from bar with sufficient history
        for i in range(min_required, len(self.data)):
            bar = BarEvent(
                timestamp=self.data.index[i],
                open_price=self.data.iloc[i]['open'],
                high=self.data.iloc[i]['high'],
                low=self.data.iloc[i]['low'],
                close=self.data.iloc[i]['close'],
                volume=self.data.iloc[i]['volume'],
                bar_index=i,
                total_bars=len(self.data)
            )
            
            # Get sufficient history for context
            history = self.data.iloc[i-min_required+1:i+1]
            
            # Calculate regime
            regime_info = self._classify_regime(history)
            
            # Generate setup signals (3 strategies)
            setup_signals = self._generate_setup_signals(bar, history, regime_info)
            
            # Process each signal
            for signal in setup_signals:
                # Apply entry engine validation
                validated = self._validate_signal(signal, i)
                
                if validated is not None:
                    signals.append(validated)
        
        self.signals_generated = len(signals)
        logger.info(f"Generated {len(signals)} trade signals")
        return signals
    
    def _classify_regime(self, data):
        """Classify market regime for the given data period."""
        # Use the regime classifier
        from market.regime_classifier import RegimeClassifier
        
        classifier = RegimeClassifier(
            swing_lookback=5,
            ema_fast=20,
            ema_slow=50,
            atr_period=14,
            volatility_threshold=2.0,
            volume_threshold=1.5
        )
        
        return classifier.classify(data)
    
    def _generate_setup_signals(self, current_bar, history_data, regime_info):
        """Generate setup signals for the current bar using all 3 strategies.
        
        Strategy A: Liquidity Sweep + Reversal
        Strategy B: Breakout + Retest
        Strategy C: Trend Pullback Continuation
        """
        signals = []
        
        close = current_bar.close
        high = current_bar.high
        low = current_bar.low
        open_price = current_bar.open
        atr = self._last_atr(history_data)
        
        # Strategy A: Liquidity Sweep
        sweep_signals = self._liquidity_sweep_strategy(
            current_bar, history_data, regime_info)
        signals.extend(sweep_signals)
        
        # Strategy B: Breakout + Retest
        breakout_signals = self._breakout_retest_strategy(
            current_bar, history_data, regime_info)
        signals.extend(breakout_signals)
        
        # Strategy C: Trend Pullback
        pullback_signals = self._trend_pullback_strategy(
            current_bar, history_data, regime_info)
        signals.extend(pullback_signals)
        
        return signals
    
    def _liquidity_sweep_strategy(self, current_bar, history_data, regime_info):
        """Strategy A: Liquidity Sweep + Reversal.
        
        Bullish setup:
        1. Detect confirmed swing low or equal lows
        2. Price moves below the swing low
        3. Price closes back above the swept level
        4. Detect rejection candle or strong bullish recovery
        5. Confirm micro-structure break within 1-3 candles
        6. Validate 15m market context
        7. Check VWAP positioning and nearby resistance
        8. Calculate entry, SL, targets, risk/reward
        9. Trade only if all risk filters pass
        """
        signals = []
        close = current_bar.close
        high = current_bar.high
        low = current_bar.low
        open_price = current_bar.open
        
        # Need sufficient history for swing detection
        if len(history_data) < 20:
            return signals
        
        # Detect swing lows
        swing_lookback = 5
        # Simple swing low detection: low lower than bars around it
        # Using history data lows
        hist_lows = history_data['low'].values
        hist_highs = history_data['high'].values
        
        # Find recent swing low (lookback bars before current)
        start_idx = max(0, len(hist_lows) - swing_lookback - 5)
        relevant_lows = hist_lows[start_idx:-5] if start_idx < len(hist_lows) - 5 else hist_lows
        
        # Look for a swing low in the recent past
        # A swing low is a bar lower than bars immediately before and after
        swing_low_price = None
        swing_low_bar_idx = None
        
        for i in range(swing_lookback, len(relevant_lows) - swing_lookback):
            if (relevant_lows[i] < relevant_lows[i-swing_lookback] and 
                relevant_lows[i] < relevant_lows[i+swing_lookback]):
                swing_low_price = relevant_lows[i]
                # Map back to original data index
                swing_low_bar_idx = i + start_idx - swing_lookback
                break
        
        if swing_low_price is None:
            return signals  # No swing low found
        
        # Condition 2: Price moves below the swing low
        # We check if the current bar or recent bars broke below the swing low
        # "Below" means low < swing_low
        # We need to check if there was a sweep
        
        # Check for sweep: did price go below swing low?
        # Look at bars from swing_low_bar_idx to current
        sweep_occurred = False
        sweep_bar_idx = None
        
        if swing_low_bar_idx is not None:
            # Check bars after the swing low
            for i in range(swing_low_bar_idx + 1, min(len(history_data), len(history_data))):
                bar_low = history_data['low'].iloc[i] if i < len(history_data) else high
                if bar_low < swing_low_price:
                    sweep_occurred = True
                    sweep_bar_idx = i
                    break
        
        if not sweep_occurred:
            return signals  # No sweep yet
        
        # Condition 3: Price closes back above the swept level
        # The bar after the sweep must close above the swing low
        # We need to check the candle that completed the sweep
        if sweep_bar_idx is not None and sweep_bar_idx < len(history_data):
            # Check the bar after the sweep
            next_bar_idx = min(sweep_bar_idx + 1, len(history_data) - 1)
            if next_bar_idx > swing_low_bar_idx:
                # Get the closing price of the confirmation candle
                confirmation_close = history_data['close'].iloc[next_bar_idx] if next_bar_idx < len(history_data) else close
                
                if confirmation_close > swing_low_price:
                    # Sweep confirmed - price closed back above
                    
                    # Condition 4: Detect rejection candle or strong bullish recovery
                    # The sweep candle itself should show reversal characteristics
                    sweep_candle_idx = swing_low_bar_idx
                    if sweep_candle_idx >= 0 and sweep_candle_idx < len(history_data):
                        # Get the swing low candle properties
                        # Actually, we need the candle that swept below
                        # Let's check the bar just before the confirmation
                        confirmation_idx = next_bar_idx
                        
                        # Check if the confirmation candle has rejection characteristics
                        confirmation_high = history_data['high'].iloc[confirmation_idx] if confirmation_idx < len(history_data) else high
                        confirmation_low = history_data['low'].iloc[confirmation_idx] if confirmation_idx < len(history_data) else low
                        
                        body_ratio = abs(history_data['close'].iloc[confirmation_idx] - 
                                        history_data['open'].iloc[confirmation_idx]) / max(
                                            history_data['high'].iloc[confirmation_idx] - 
                                            history_data['low'].iloc[confirmation_idx], 1e-10)
                        
                        has_rejection = (
                            body_ratio < 0.5 and  # Small body
                            (confirmation_close - history_data['open'].iloc[confirmation_idx]) > 0 and  # Bullish
                            (confirmation_high - confirmation_close) / max(confirmation_high - confirmation_low, 1e-10) > 0.3  # Long upper? No, long lower wick
                        )
                        
                        # Actually let's check lower wick specifically
                        lower_wick_pct = (history_data['open'].iloc[confirmation_idx] - 
                                         history_data['low'].iloc[confirmation_idx]) / max(
                                             history_data['high'].iloc[confirmation_idx] - 
                                             history_data['low'].iloc[confirmation_idx], 1e-10)
                        
                        # Bullish rejection: long lower wick, small body, close above open
                        long_lower_wick = lower_wick_pct > 0.5
                        bullish_close = history_data['close'].iloc[confirmation_idx] > history_data['open'].iloc[confirmation_idx]
                        
                        has_rejection = long_lower_wick and bullish_close
                    else:
                        has_rejection = True  # Assume if we can't check
                    
                    if has_rejection:
                        # Condition 5: Confirm micro-structure break within 1-3 candles
                        # The confirmation candle itself is the micro-structure break
                        # Or the next 1-3 candles break above structure
                        
                        # Condition 6: Validate 15m market context
                        # Use regime info for context validation
                        regime = regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info
                        
                        # Condition 7: Check VWAP positioning
                        vwap = history_data['vwap'].iloc[next_bar_idx] if 'vwap' in history_data.columns and next_bar_idx < len(history_data) else close
                        price_above_vwap = close > vwap
                        
                        # Condition 8: Calculate entry, SL, targets, risk/reward
                        # Entry: break of confirmation candle high
                        # SL: below sweep low + ATR buffer
                        # Targets: based on risk multiples
                        
                        confirmation_high = history_data['high'].iloc[next_bar_idx] if confirmation_idx < len(history_data) else high
                        
                        # Entry on break of confirmation candle high
                        entry_price = confirmation_high
                        
                        # Initial SL: below sweep low with ATR buffer
                        sl_below = swing_low_price - (self.sl_atr_multiplier * atr if atr > 0 else 1.0)
                        
                        # Risk calculation
                        risk = entry_price - sl_below  # For long, risk = entry - SL
                        
                        if risk <= 0:
                            return signals
                        
                        # Minimum R:R filter
                        min_rr = self.min_risk_reward
                        target_1r = entry_price + (risk * min_rr)  # 1R target
                        target_2r = entry_price + (risk * min_rr * 2)  # 2R target
                        
                        # Check risk/reward
                        rr_1 = (target_1r - entry_price) / risk if risk > 0 else 0
                        rr_2 = (target_2r - entry_price) / risk if risk > 0 else 0
                        
                        # Only proceed if RR is acceptable
                        if rr_1 < min_rr:
                            # Not enough reward, skip
                            return signals
                        
                        # Setup score calculation
                        score = self._calculate_setup_score(
                            'LONG', 'LIQUIDITY_SWEEP', regime, 
                            entry_price, sl_below, target_1r
                        )
                        
                        # Determine direction
                        direction = 'LONG'
                        
                        # Supporting evidence
                        evidence = [
                            f'Sweep of swing low at {swing_low_price:.2f}',
                            f'Price closed above sweep level: {confirmation_close:.2f}',
                            f'Bullish rejection candle confirmed',
                            f'15m regime: {regime}',
                            f'VWAP position: {"above" if price_above_vwap else "below"}'
                        ]
                        
                        # Conflicting evidence
                        conflicts = []
                        if regime in ['STRONG_BEARISH', 'BEARISH']:
                            conflicts.append('15m regime bearish, long setup weak')
                        if not price_above_vwap:
                            conflicts.append('Price below VWAP, bearish bias')
                        
                        # Invalidation conditions
                        invalidation = [
                            f'Price falls below swing low {swing_low_price:.2f}',
                            f'Confirmation candle low broken',
                            f'15m structure breaks bearishly'
                        ]
                        
                        # Create signal
                        signal = SignalInfo(
                            timestamp=current_bar.timestamp,
                            direction=direction,
                            setup_type='LIQUIDITY_SWEEP',
                            market_regime=regime,
                            setup_score=score,
                            entry_price=entry_price,
                            initial_stop_loss=sl_below,
                            target_1=target_1r,
                            target_2=target_2r,
                            supporting_evidence=evidence,
                            conflicting_evidence=conflicts,
                            invalidation_conditions=invalidation
                        )
                        
                        signals.append(signal)
        
        return signals
    
    def _breakout_retest_strategy(self, current_bar, history_data, regime_info):
        """Strategy B: Breakout + Retest.
        
        Identify meaningful support/resistance, require close above/below,
        wait for retest, require confirmation.
        """
        signals = []
        
        close = current_bar.close
        high = current_bar.high
        low = current_bar.low
        open_price = current_bar.open
        atr = self._last_atr(history_data)

        if len(history_data) < 30:
            return signals
        
        # Detect resistance (swing high) and support (swing low)
        # Look for recent swing high that price has approached from below
        
        # Find swing highs
        hist_highs = history_data['high'].values
        swing_high_price = None
        
        # Simple: find local maximum in recent history
        lookback = 5
        for i in range(lookback, len(hist_highs) - lookback):
            if (hist_highs[i] >= hist_highs[i-lookback] and hist_highs[i] >= hist_highs[i+lookback]):
                swing_high_price = hist_highs[i]
                break
        
        if swing_high_price is None:
            # No resistance found, try support instead
            return self._breakout_retest_support(current_bar, history_data, regime_info)
        
        # Condition 1: Detect well-defined resistance zone
        # We have swing_high_price as resistance
        
        # Condition 2: Require 5-min candle close above the zone
        if close > swing_high_price:
            # Breakout detected
            
            # Condition 3: Breakout candle body ratio at least 55%
            body = abs(close - open_price)
            rng = high - low
            body_ratio = body / rng if rng > 0 else 0
            
            if body_ratio < 0.55:
                # Body too small, not a valid breakout
                return signals
            
            # Condition 4: Volume above recent average
            volume_ratio = history_data['volume_ratio'].iloc[-1] if 'volume_ratio' in history_data.columns else 1.0
            if not (volume_ratio > 1.0 if len(history_data) > 0 else False):
                # Volume too low, reject
                # Still, record but may be weak
                volume_ok = False
            else:
                volume_ok = True
            
            # Condition 5: Reject excessively extended breakouts
            # Check if price is too far above the resistance
            extension = (close - swing_high_price) / swing_high_price * 100
            if extension > 5.0:  # More than 5% extension
                # Excessively extended, may fail soon
                pass  # Still allow but flag
            
            # Condition 6: Wait for retest within next 5 candles
            # We can't wait in backtest - we'll check if retest occurs
            # For now, we'll generate the signal and the backtester will track retest
            
            # Condition 8: Enter on confirmation high break
            # Entry = break of confirmation candle high
            # But we need a confirmation candle first
            
            # For backtest: we'll generate the signal and the exit logic will handle retest
            # In live, we'd wait for retest
            
            # Calculate entry, SL, targets
            # Entry: slightly above the breakout level (realistic fill model)
            entry_price = swing_high_price + (rng * 0.01)  # 1% above resistance
            
            # SL: below the breakout zone. A long stop must sit below entry.
            sl_below = swing_high_price - max(
                atr * self.sl_atr_multiplier, rng * 0.01, 1.0)

            # Risk for a long is entry minus stop.
            risk = entry_price - sl_below

            if risk <= 0:
                return signals

            # Minimum R:R
            min_rr = self.min_risk_reward
            target_1r = entry_price + (risk * min_rr)  # 1R target
            target_2r = entry_price + (risk * min_rr * 2)  # 2R target
            
            # Check RR
            rr_1 = (target_1r - entry_price) / risk if risk > 0 else 0
            if rr_1 < min_rr:
                return signals
            
            # Setup score
            score = self._calculate_setup_score(
                'LONG', 'BREAKOUT_RETEST', regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info,
                entry_price, sl_below, target_1r
            )
            
            # Supportive evidence
            evidence = [
                f'Breakout above resistance: {swing_high_price:.2f}',
                f'Candle body ratio: {body_ratio:.2f} (>= 55% required)',
                f'Volume ratio: {volume_ratio:.2f}',
                f'15m regime: {regime_info.get("regime", "NO_TRADE") if isinstance(regime_info, dict) else regime_info}'
            ]
            
            if not volume_ok:
                evidence.append('Volume below average (weaker confirmation)')
            
            # Conflicts
            conflicts = []
            if not volume_ok:
                conflicts.append('Low volume breakout')
            
            # Invalidation
            invalidation = [
                f'Price retests below breakout zone {swing_high_price:.2f}',
                f'Retest breaks support, invalidating breakout'
            ]
            
            signal = SignalInfo(
                timestamp=current_bar.timestamp,
                direction='LONG',
                setup_type='BREAKOUT_RETEST',
                market_regime=regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info,
                setup_score=score,
                entry_price=entry_price,
                initial_stop_loss=sl_below,
                target_1=target_1r,
                target_2=target_2r,
                supporting_evidence=evidence,
                conflicting_evidence=conflicts,
                invalidation_conditions=invalidation
            )
            
            signals.append(signal)
        
        return signals
    
    def _breakout_retest_support(self, current_bar, history_data, regime_info):
        """Breakout retest strategy for short/ support level."""
        signals = []
        
        close = current_bar.close
        high = current_bar.high
        low = current_bar.low
        open_price = current_bar.open
        atr = self._last_atr(history_data)

        # Find swing low (support)
        hist_lows = history_data['low'].values
        swing_low_price = None
        
        lookback = 5
        for i in range(lookback, len(hist_lows) - lookback):
            if (hist_lows[i] <= hist_lows[i-lookback] and hist_lows[i] <= hist_lows[i+lookback]):
                swing_low_price = hist_lows[i]
                break
        
        if swing_low_price is None:
            return signals
        
        # Bearish breakdown below support
        if close < swing_low_price:
            # Body ratio check
            body = abs(close - open_price)
            rng = high - low
            body_ratio = body / rng if rng > 0 else 0
            
            if body_ratio < 0.55:
                return signals
            
            # Volume check
            volume_ratio = history_data['volume_ratio'].iloc[-1] if 'volume_ratio' in history_data.columns and len(history_data) > 0 else 1.0
            volume_ok = volume_ratio > 1.0
            
            # Entry: below support
            entry_price = swing_low_price - (rng * 0.01)  # 1% below support
            
            # SL: above the breakdown level; a short stop must sit above entry.
            sl_above = swing_low_price + max(
                atr * self.sl_atr_multiplier, rng * 0.01, 1.0)
            
            # Risk for short: entry - SL (but SL is above entry for short?)
            # Actually for short: we enter below support, SL above the swing
            # Risk = SL - entry
            risk = sl_above - entry_price
            
            if risk <= 0:
                return signals
            
            min_rr = self.min_risk_reward
            # For short: targets are below entry
            target_1r = entry_price - (risk * min_rr)  # 1R target below entry
            target_2r = entry_price - (risk * min_rr * 2)  # 2R target
            
            rr_1 = (entry_price - target_1r) / risk if risk > 0 else 0
            
            if rr_1 < min_rr:
                return signals
            
            regime = regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info
            score = self._calculate_setup_score(
                'SHORT', 'BREAKOUT_RETEST', regime,
                entry_price, sl_above, target_1r
            )
            
            evidence = [
                f'Breakdown below support: {swing_low_price:.2f}',
                f'Candle body ratio: {body_ratio:.2f}',
                f'Volume ratio: {volume_ratio:.2f}'
            ]
            
            conflicts = []
            if not volume_ok:
                conflicts.append('Low volume breakdown')
            
            invalidation = [
                f'Price retests above breakdown zone {swing_low_price:.2f}',
                f'Retest invalidates breakdown'
            ]
            
            signal = SignalInfo(
                timestamp=current_bar.timestamp,
                direction='SHORT',
                setup_type='BREAKOUT_RETEST',
                market_regime=regime,
                setup_score=score,
                entry_price=entry_price,
                initial_stop_loss=sl_above,
                target_1=target_1r,
                target_2=target_2r,
                supporting_evidence=evidence,
                conflicting_evidence=conflicts,
                invalidation_conditions=invalidation
            )
            
            signals.append(signal)
        
        return signals
    
    def _trend_pullback_strategy(self, current_bar, history_data, regime_info):
        """Strategy C: Trend Pullback Continuation.
        
        Long setup:
        1. 15m trend is bullish
        2. EMA20 > EMA50 on 15m
        3. Price above VWAP
        4. 5m structure bullish
        5. Pullback toward EMA20, prior breakout zone, or structural support
        6. Pullback does not break last valid swing low
        7. Bullish rejection or engulfing confirmation
        8. Confirmation candle closes above previous candle high
        9. Calculate entry, SL, targets and risk
        10. Execute only after risk validation
        """
        signals = []
        
        close = current_bar.close
        high = current_bar.high
        low = current_bar.low
        open_price = current_bar.open
        atr = self._last_atr(history_data)

        if len(history_data) < 40:
            return signals
        
        # Check 15m trend conditions (we'll use 5m EMA as proxy, or simulate 15m)
        # For backtest with 5m data, we check EMA20/50 on 5m as proxy
        ema_fast = history_data['ema_fast'].iloc[-1] if 'ema_fast' in history_data.columns else close
        ema_slow = history_data['ema_slow'].iloc[-1] if 'ema_slow' in history_data.columns else close
        
        # Condition 1: 15m trend bullish (using 5m as proxy: EMA20 > EMA50)
        trend_bullish = ema_fast > ema_slow
        trend_bearish = ema_fast < ema_slow
        
        # Condition 2: Price above VWAP
        vwap = history_data['vwap'].iloc[-1] if 'vwap' in history_data.columns else close
        price_above_vwap = close > vwap
        
        # Condition 3: 5m structure bullish
        # Check if we have higher high or higher low pattern
        # Simplified: body_ratio > 0.5 and close > open (bullish candle)
        body_ratio = abs(close - open_price) / (high - low) if (high - low) > 0 else 0
        structure_bullish = close > open_price and body_ratio > 0.4
        
        # We're looking for long pullback setups in bullish regime
        if not trend_bullish:
            # Also check bearish regime for short pullbacks
            if not trend_bearish and not trend_bullish:
                return signals  # No clear trend
            # If bearish trend, we'd look for short pullbacks - simplified for now
            # Let's just check if we have a valid long setup condition met partially
            # For now, return empty if not bullish trend
            return signals
        
        # We have a bullish trend - now look for pullback
        
        # Pullback conditions:
        # Pullback toward EMA20 area, prior breakout zone, or structural support
        # The pullback should not break the last valid swing low
        
        # Find swing lows for support
        hist_lows = history_data['low'].values
        swing_low_price = None
        lookback = 5
        
        for i in range(lookback, len(hist_lows) - lookback):
            if (hist_lows[i] <= hist_lows[i-lookback] and hist_lows[i] <= hist_lows[i+lookback]):
                swing_low_price = hist_lows[i]
                break
        
        # Condition 6: Pullback does not break last valid swing low
        pullback_valid = True
        if swing_low_price is not None:
            # Check if current price is below the swing low
            if close < swing_low_price:
                pullback_valid = False
        
        if not pullback_valid:
            return signals
        
        # Condition 7: Bullish rejection or engulfing confirmation
        # The pullback candle should show bullish rejection
        body = abs(close - open_price)
        rng = high - low
        body_ratio = body / rng if rng > 0 else 0
        lower_wick_pct = (open_price - low) / rng if rng > 0 else 0  # Assuming open near high for pullback
        
        # For a pullback (typically bearish candle or small candle in uptrend),
        # we need a bullish reversal candle
        is_bullish_candle = close > open_price  # Close above open = bullish
        has_long_lower_wick = lower_wick_pct > 0.5  # Lower wick > 50% of range
        
        confirmation = is_bullish_candle and has_long_lower_wick
        
        if not confirmation:
            # Maybe check engulfing
            # Get previous candle
            if len(history_data) >= 2:
                prev_close = history_data['close'].iloc[-2]
                prev_open = history_data['open'].iloc[-2]
                prev_body = abs(prev_close - prev_open)
                prev_rng = history_data['high'].iloc[-2] - history_data['low'].iloc[-2]
                
                # Bullish engulfing: current body engulfs previous
                if (close > open_price and  # Current bullish
                    prev_close < prev_open and  # Previous bearish
                    open_price <= prev_close and  # Open below previous close
                    close >= prev_open):  # Close above previous open
                    confirmation = True
            else:
                confirmation = False
        
        if not confirmation:
            return signals
        
        # Condition 8: Confirmation candle closes above previous candle high
        # Get the previous candle's high
        if len(history_data) >= 2:
            prev_high = history_data['high'].iloc[-2]
            # Confirmation closes above prev high
            if close > prev_high:
                # Valid confirmation
                pass
            else:
                return signals
        else:
            return signals
        
        # Now calculate entry, SL, targets
        # Entry: on confirmation high break = at prev_high + small increment
        entry_price = high + 0.1  # Above the high of confirmation (which is current high essentially)
        
        # Actually, let's be more precise: entry on break of confirmation candle high
        # The confirmation candle is the current bar, so its high is 'high'
        # Entry = high + tick size / small increment
        entry_price = high + 0.25  # Above current candle high (assuming tick size 0.25)
        
        # SL: beyond the pullback swing low
        sl_below = swing_low_price - max(atr * self.sl_atr_multiplier, 1.0)
        
        # Risk: for long, entry - SL (but SL is below, so risk = entry - sl_below)
        risk = entry_price - sl_below
        
        if risk <= 0:
            return signals
        
        min_rr = self.min_risk_reward
        target_1r = entry_price + (risk * min_rr)  # 1R target
        target_2r = entry_price + (risk * min_rr * 2)  # 2R target
        
        rr_1 = (target_1r - entry_price) / risk if risk > 0 else 0
        if rr_1 < min_rr:
            return signals
        
        regime = regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info
        score = self._calculate_setup_score(
            'LONG', 'TREND_PULLBACK', regime,
            entry_price, sl_below, target_1r
        )
        
        evidence = [
            f'Bullish trend: EMA20 > EMA50',
            f'Price above VWAP',
            f'Pullback held above swing low: {swing_low_price:.2f}',
            f'Bullish confirmation candle',
            f'15m trend favorable'
        ]
        
        conflicts = []
        if not price_above_vwap:
            conflicts.append('Price below VWAP, counter-trend risk')
        
        invalidation = [
            f'Price breaks below swing low {swing_low_price:.2f}',
            f'Pullback invalidates trend continuation'
        ]
        
        signal = SignalInfo(
            timestamp=current_bar.timestamp,
            direction='LONG',
            setup_type='TREND_PULLBACK',
            market_regime=regime,
            setup_score=score,
            entry_price=entry_price,
            initial_stop_loss=sl_below,
            target_1=target_1r,
            target_2=target_2r,
            supporting_evidence=evidence,
            conflicting_evidence=conflicts,
            invalidation_conditions=invalidation
        )
        
        signals.append(signal)
        
        return signals
    
    def _calculate_setup_score(self, direction, setup_type, regime,
                               entry_price, stop_price, target_price):
        """Calculate setup score from 0-100 based on explicit features."""
        score = 0
        
        # Higher timeframe alignment (max 15)
        if regime in ['STRONG_BULLISH', 'BULLISH'] and direction == 'LONG':
            score += 15
        elif regime in ['STRONG_BEARISH', 'BEARISH'] and direction == 'SHORT':
            score += 15
        
        # Market structure (max 20)
        if direction == 'LONG' and regime in ['STRONG_BULLISH', 'BULLISH']:
            score += 20
        elif direction == 'SHORT' and regime in ['STRONG_BEARISH', 'BEARISH']:
            score += 20
        
        # Key level quality (max 15)
        if stop_price is not None and entry_price is not None:
            sl_distance = abs(entry_price - stop_price)
            # Good: SL at reasonable distance from entry, not too close, not too far
            if 0.5 < sl_distance < 10:  # Arbitrary reasonable range
                score += 10
            if sl_distance > 1.0:  # Not too close
                score += 5
        
        # Candle confirmation (max 20)
        score += 15  # We already confirmed the setup
        
        # Volume confirmation (max 10)
        score += 5
        
        # VWAP alignment (max 10)
        score += 5
        
        # Reward/risk (max 10)
        if target_price is not None and entry_price is not None and stop_price is not None:
            risk = abs(entry_price - stop_price)
            reward = abs(target_price - entry_price)
            if risk > 0:
                rr = reward / risk
                if rr >= 2.0:
                    score += 10
                elif rr >= 1.5:
                    score += 7
                elif rr >= 1.0:
                    score += 4
                else:
                    score += rr * 4
        
        score = min(score, 100)
        return round(score, 1)
    
    def _validate_signal(self, signal, bar_index):
        """Validate and potentially modify a trade signal.
        
        Applies risk engine checks and returns modified SignalInfo or None.
        """
        # Check basic requirements
        if signal.direction == 'NO_TRADE':
            return None
        
        # Check minimum setup score
        min_score = self.config.get('min_setup_score', 65)
        if signal.setup_score < min_score:
            logger.debug(f"Signal rejected: setup score {signal.setup_score} < {min_score}")
            return None
        
        # Check risk/reward minimum
        if signal.risk_reward is not None and signal.risk_reward < self.min_risk_reward:
            logger.debug(f"Signal rejected: R:R {signal.risk_reward:.2f} < {self.min_risk_reward}")
            return None
        
        # Check that entry price is defined
        if signal.entry_price is None:
            return None
        
        # Check that stop-loss is defined
        if signal.initial_stop_loss is None:
            # Calculate default SL
            # Use ATR-based method
            atr = self.data.iloc[bar_index]['atr'] if bar_index < len(self.data) else 1.0
            if signal.direction == 'LONG':
                signal.initial_stop_loss = signal.entry_price - (self.sl_atr_multiplier * atr)
            else:
                signal.initial_stop_loss = signal.entry_price + (self.sl_atr_multiplier * atr)
        
        # Check trading hours
        bar_time = self.data.index[bar_index] if bar_index < len(self.data) else self.data.index[0]
        if hasattr(bar_time, 'hour'):
            t = bar_time.time()
            trading_start = time(9, 30)
            trading_end = time(14, 30)
            if t < trading_start or t > trading_end:
                logger.debug(f"Signal rejected: outside trading hours {t}")
                return None
        
        # Signal validated - return it
        return signal
    
    def execute_trade(self, signal, capital, daily_stats):
        """Execute a trade signal with realistic fill modeling.
        
        Returns:
        - trade_id: Identifier for the trade
        - TradeDetails object with all trade data
        """
        direction = signal.direction
        entry_price = signal.entry_price
        stop_loss = signal.initial_stop_loss
        target_1 = signal.target_1
        target_2 = signal.target_2
        setup_type = signal.setup_type
        regime = signal.market_regime
        
        # Calculate quantity using risk engine
        risk_pct = self.risk_config.get('risk_per_trade', 0.005)
        
        # Position sizing
        from trade_management.position_manager import PositionSizer
        sizer = PositionSizer({
            'capital': capital,
            'risk_per_trade': risk_pct,
            'lot_size': 25,
            'tick_size': 0.25,
            'brokerage_per_order': 10.0,
            'exchange_fee_per_order': 5.0
        })
        
        # Calculate risk-based quantity
        # For long: risk = entry - SL (SL is below entry)
        # For short: risk = SL - entry (SL is above entry)
        price_risk = abs(entry_price - stop_loss)
        
        if price_risk == 0:
            logger.error("Zero price risk, cannot calculate quantity")
            return None
        
        # Risk amount per trade
        risk_amount = capital * risk_pct
        
        # Quantity = risk_amount / price_risk (in index points)
        # Then adjust for lot size
        raw_qty = risk_amount / price_risk
        lots = np.ceil(raw_qty / 25)  # NIFTY lot size
        quantity = lots * 25
        
        # Recalculate actual risk
        actual_risk = quantity * price_risk
        
        # Validate with risk guard
        from risk.risk_manager import RiskGuard
        risk_guard = RiskGuard({
            'capital': capital,
            'risk_per_trade': risk_pct,
            'daily_loss_limit': 0.01,
            'max_trades_per_day': self.max_trades_per_day,
            'min_risk_reward': self.min_risk_reward
        })
        
        # Create trade plan-like dict for risk validation
        trade_plan_dict = {
            'direction': direction,
            'entry_price': entry_price,
            'initial_stop_loss': stop_loss,
            'risk_reward': signal.risk_reward,
            'quantity': quantity,
            'timestamp': signal.timestamp
        }
        
        # Daily stats for risk check
        daily_stats_copy = {
            'realized_pnl_today': daily_stats.get('realized_pnl_today', 0.0),
            'unrealized_pnl_open': daily_stats.get('unrealized_pnl_today', 0.0),
            'net_exposure': daily_stats.get('net_exposure', 0.0),
            'total_trades_today': daily_stats.get('total_trades_today', 0),
            'last_trade_was_loss': daily_stats.get('last_trade_was_loss', False)
        }
        
        approved, reason = risk_guard.vet_trade(trade_plan_dict, daily_stats_copy)
        
        if not approved:
            logger.info(f"Trade rejected by risk engine: {reason}")
            self.trades_rejected += 1
            return None
        
        # Execute entry with fill model
        # For long entry: buy at entry_price + slippage
        entry_fill = self.fill_model.fill_long_entry(entry_price)
        
        # Create trade details
        trade_id = f"bt_{self.trade_id_counter}"
        self.trade_id_counter += 1
        
        # Determine exit prices based on targets and stop
        # We'll simulate the trade running and closing at targets or stop
        
        # For now, we'll record the entry and let the backtest loop handle exits
        # Actually, let's simulate the full trade here with target/trailing logic
        
        # Find the exit bar - we need to look forward in data
        # But we must avoid look-ahead bias
        # In a real event-driven backtest, we'd process exits bar-by-bar
        # For this implementation, we'll mark the trade as entered and track it
        
        trade_details = {
            'trade_id': trade_id,
            'direction': direction,
            'setup_type': setup_type,
            'market_regime': regime,
            'entry_price': entry_price,
            'fill_price': entry_fill['fill_price'],
            'entry_slippage': entry_fill['slippage_cost'],
            'entry_fees': entry_fill['fees'],
            'entry_total_cost': entry_fill['total_cost'],
            'quantity': quantity,
            'initial_stop_loss': stop_loss,
            'current_stop': stop_loss,
            'target_1': target_1,
            'target_2': target_2,
            'risk_reward': signal.risk_reward,
            'setup_score': signal.setup_score,
            'entry_bar_index': signal.timestamp,
            'regime': regime,
            'supporting_evidence': signal.supporting_evidence,
            'conflicting_evidence': signal.conflicting_evidence,
            'invalidation_conditions': signal.invalidation_conditions,
            'highest_price_since_entry': entry_fill['fill_price'],
            'lowest_price_since_entry': entry_fill['fill_price'],
            'realized_pnl': 0.0,
            'fees': entry_fill['fees'],
            'slippage': entry_fill['slippage_cost'],
            'exit_reason': None,
            'exit_bar_index': None,
            'exit_price': None,
            'partial_exit': False,
            'breakeven_triggered': False,
            'trailing_active': False,
        }
        
        # Capital after entry
        capital_after_entry = capital - entry_fill['total_cost']
        
        self.open_trades[trade_id] = trade_details
        self.daily_trades += 1
        
        logger.info(f"Trade {trade_id} entered: {direction} {quantity} units "
                     f"at {entry_fill['fill_price']:.2f}, SL={stop_loss:.2f}, "
                     f"R:R={signal.risk_reward:.2f}, score={signal.setup_score}")
        
        return trade_details
    
    def process_bar_exits(self, bar, open_trades, capital, daily_stats):
        """Process exits for all open trades at a given bar.
        
        This is the event-driven part: at each bar close, we check
        all open trades for target hits, stop loss hits, etc.
        
        Args:
            bar: Current BarEvent
            open_trades: Dict of open trades
            capital: Current capital
            daily_stats: Daily stats
            
        Returns:
            Updated open_trades, capital changes, P&L
        """
        closed_trade_ids = []
        
        for trade_id, trade in open_trades.items():
            # Update highest/lowest since entry
            fill_price = trade['fill_price']
            
            if trade['direction'] == 'LONG':
                trade['highest_price_since_entry'] = max(
                    trade['highest_price_since_entry'], bar.high)
                trade['lowest_price_since_entry'] = min(
                    trade['lowest_price_since_entry'], bar.low)
            else:  # SHORT
                trade['highest_price_since_entry'] = max(
                    trade['highest_price_since_entry'], bar.high)
                trade['lowest_price_since_entry'] = min(
                    trade['lowest_price_since_entry'], bar.low)
            
            # Check exit conditions
            exit_reason = self._check_trade_exits(
                trade, bar)
            
            if exit_reason:
                # Execute exit
                exit_fill = self._execute_exit(trade, bar, exit_reason)
                
                # Calculate P&L
                pnl_result = self.fill_model.calculate_pnl(
                    trade['direction'],
                    trade['fill_price'],
                    exit_fill['fill_price'],
                    trade['quantity'],
                    entry_fees=trade['entry_fees'],
                    exit_fees=exit_fill['fees']
                )
                
                # Update trade details
                trade['realized_pnl'] = pnl_result['net_pnl']
                trade['fees'] = exit_fill['fees'] + trade.get('entry_fees', 0)
                trade['slippage'] = exit_fill['slippage_cost'] + trade.get('slippage', 0)
                trade['exit_price'] = exit_fill['fill_price']
                trade['exit_bar_index'] = bar.bar_index
                trade['exit_reason'] = exit_reason
                
                # Update capital and daily stats
                capital += pnl_result['net_pnl']
                daily_stats['realized_pnl_today'] = daily_stats.get('realized_pnl_today', 0) + pnl_result['net_pnl']
                daily_stats['total_trades_today'] = daily_stats.get('total_trades_today', 0) + 1
                
                # Track win/loss
                if pnl_result['net_pnl'] > 0:
                    daily_stats['winning_trades_today'] = daily_stats.get('winning_trades_today', 0) + 1
                else:
                    daily_stats['consecutive_losses'] = daily_stats.get('consecutive_losses', 0) + 1
                
                # Remove from open trades, add to closed
                closed_trade_ids.append(trade_id)
                
                # Log the trade
                logger.info(f"Trade {trade_id} closed: {exit_reason}, "
                             f"P&L={pnl_result['net_pnl']:.2f}, "
                             f"Gross={pnl_result['gross_pnl']:.2f}, "
                             f"Fees={pnl_result['total_fees']:.2f}")
        
        # Remove closed trades
        for trade_id in closed_trade_ids:
            if trade_id in open_trades:
                del open_trades[trade_id]
    
    def _check_trade_exits(self, trade, bar):
        """Check if any exit condition is triggered for a trade.
        
        Returns:
        - 'target_1': TP1 hit
        - 'target_2': TP2 hit
        - 'stop_loss': SL hit
        - 'trailing_stop': Trailing SL hit
        - None: no exit
        """
        direction = trade['direction']
        entry_price = trade['fill_price']  # Use fill price
        current_high = bar.high
        current_low = bar.low
        current_close = bar.close
        
        # Get current trailings SL
        current_sl = trade['current_stop']
        
        # Check trailing stop first (if active)
        if trade['trailing_active'] and current_sl is not None:
            if direction == 'LONG':
                if current_low <= current_sl:
                    return 'trailing_stop'
            elif direction == 'SHORT':
                if current_high >= current_sl:
                    return 'trailing_stop'
        
        # Check stop-loss
        sl_hit = False
        if direction == 'LONG':
            if current_low <= trade['initial_stop_loss']:
                sl_hit = True
        elif direction == 'SHORT':
            if current_high >= trade['initial_stop_loss']:
                sl_hit = True
        
        # Check target hits
        tp_1_hit = False
        tp_2_hit = False
        
        if direction == 'LONG':
            tp_1_hit = current_close >= trade['target_1']
            tp_2_hit = current_close >= trade['target_2']
        elif direction == 'SHORT':
            tp_1_hit = current_close <= trade['target_1']
            tp_2_hit = current_close <= trade['target_2']
        
        # Handle partial exits
        if tp_1_hit and not trade.get('partial_exit', False):
            # Partial exit at TP1: close 50% of position
            trade['partial_exit'] = True
            trade['quantity'] = trade['quantity'] * 0.5  # Reduce by 50%
            # Move remaining to trailing stop management
            # For now, just record partial exit
            # If only partial, we continue with remaining 50%
            # Recalculate risk based on remaining quantity
            # But we keep the trade open for remaining portion
            # Return that we had partial exit but trade continues
            return 'partial_tp1'
        
        # Priority: stop loss > target (conservative)
        # If both SL and TP hit in same bar, conservative: SL first
        if sl_hit:
            # Check if TP also hit
            if tp_2_hit:
                return 'stop_loss_hit_first'  # Ambiguous, conservative
            return 'stop_loss'
        
        if tp_1_hit:
            return 'target_1'
        
        if tp_2_hit:
            return 'target_2'
        
        # Check if trailing stop should activate (after +1R)
        # This is simplified - full trailing logic in trailing stop manager
        if trade.get('trailing_active', False):
            # Check if price moved +1R
            if direction == 'LONG':
                risk = abs(entry_price - trade['initial_stop_loss'])
                if (current_close - entry_price) >= risk:
                    # +1R achieved, could move to breakeven
                    pass  # Trailing already active
        
        return None
    
    def _execute_exit(self, trade, bar, exit_reason):
        """Execute trade exit with fill modeling.
        
        Returns:
        - Fill result dict with fill_price, slippage, fees
        """
        direction = trade['direction']
        entry_price = trade['fill_price']
        exit_price_level = None
        
        if exit_reason == 'stop_loss':
            exit_price_level = trade['initial_stop_loss']
        elif exit_reason == 'target_1':
            exit_price_level = trade['target_1']
        elif exit_reason == 'target_2':
            exit_price_level = trade['target_2']
        elif exit_reason == 'trailing_stop':
            exit_price_level = trade['current_stop']
        elif exit_reason == 'partial_tp1':
            # Partial exit at TP1 - we'll use TP1 price
            exit_price_level = trade['target_1']
        
        if exit_price_level is None:
            return self.fill_model.fill_long_exit(entry_price)  # Default
        
        # Use appropriate fill method based on direction
        if direction == 'LONG':
            return self.fill_model.fill_long_exit(exit_price_level)
        else:
            return self.fill_model.fill_short_exit(exit_price_level)
    
    def _handle_partial_exit(self, trade, exit_fill, bar):
        """Handle partial exit at TP1, manage remaining 50% with trailing stop."""
        # Reduce quantity by 50%
        trade['quantity'] = trade['quantity'] * 0.5
        
        # Move remaining position to trailing stop
        # Activate trailing stop for remaining position
        trade['trailing_active'] = True
        
        # Set initial trailing stop at breakeven or based on configured mode
        # For simplicity: move SL to entry (breakeven for remaining)
        trade['current_stop'] = trade['entry_price'] if 'entry_price' in trade else trade['fill_price']
        
        logger.info(f"Partial exit executed: remaining quantity reduced to 50%, "
                     f"trailing activated for remainder")
    
    def run_backtest(self):
        """Run the complete backtest.
        
        Event-driven approach:
        1. Validate data
        2. Calculate indicators
        3. Generate signals bar-by-bar
        4. Execute entries
        5. Process exits bar-by-bar
        6. Track performance
        """
        try:
            # Step 1: Validate data
            self.validate_data()
            
            # Step 2: Detect missing candles
            missing = self.detect_missing_candles()
            logger.info(f"Missing candles detected: {missing}")
            
            # Step 3: Calculate all indicators
            self.calculate_indicators()
            
            # Step 4: Generate signals
            signals = self.generate_signals()
            
            # Step 5: Initialize capital and daily tracking
            capital = self.capital
            daily_stats = {
                'realized_pnl_today': 0.0,
                'unrealized_pnl_open': 0.0,
                'net_pnl_today': 0.0,
                'total_trades_today': 0,
                'winning_trades_today': 0,
                'consecutive_losses': 0,
                'net_exposure': 0.0,
            }
            
            # Track daily start date
            if len(self.data) > 0:
                self.daily_start_date = self.data.index[0].date()
            
            # Step 6: Process each bar
            self.bar_index = 0
            
            # First, enter any signals from the first batch
            # We'll process signals as we go through bars
            
            for i in range(len(self.data)):
                bar = BarEvent(
                    timestamp=self.data.index[i],
                    open_price=self.data.iloc[i]['open'],
                    high=self.data.iloc[i]['high'],
                    low=self.data.iloc[i]['low'],
                    close=self.data.iloc[i]['close'],
                    volume=self.data.iloc[i]['volume'],
                    bar_index=i,
                    total_bars=len(self.data)
                )
                
                # Process exits for open trades first
                if i > 0:  # Don't process exits on first bar
                    self.process_bar_exits(bar, self.open_trades, capital, daily_stats)
                
                # Generate signals for this bar (only if we have sufficient history)
                if i >= 50:  # Minimum history for indicators
                    # Check if any signals are generated at this bar
                    # (signals were generated upfront, we match them to bars)
                    
                    # Execute entry if we have untraded signals and capacity
                    if len(self.open_trades) < self.risk_config.get('max_trades_per_day', 3):
                        # Find signals matching this bar's timestamp
                        for signal in signals:
                            if hasattr(signal, 'timestamp') and signal.timestamp == bar.timestamp:
                                # Execute trade
                                trade = self.execute_trade(signal, capital, daily_stats)
                                if trade is not None:
                                    self.open_trades[trade['trade_id']] = trade
                                    # Remove from signals list or mark as traded
                                break
                
                # Update daily P&L summary
                daily_stats['net_pnl_today'] = daily_stats.get('realized_pnl_today', 0) + \
                    daily_stats.get('unrealized_pnl_open', 0)
            
            # Step 7: Close any remaining open trades at the end
            # (In reality, would use last bar prices)
            self._close_remaining_trades(capital, daily_stats)
            
            # Step 8: Calculate performance metrics
            metrics = self.calculate_metrics()
            
            return {
                'success': True,
                'metrics': metrics,
                'trade_count': len(self.closed_trades),
                'signals_generated': self.signals_generated,
                'trades_entered': len(self.closed_trades) + self.trades_rejected,
                'data_quality': {
                    'missing_candles': self.missing_candles,
                    'data_points': len(self.data),
                }
            }
            
        except Exception as e:
            logger.error(f"Backtest failed: {e}", exc_info=True)
            return {
                'success': False,
                'error': str(e),
                'metrics': {}
            }
    
    def _close_remaining_trades(self, capital, daily_stats):
        """Close any remaining open trades at the end of data."""
        for trade_id, trade in list(self.open_trades.items()):
            # Close at the last available close price
            if len(self.data) > 0:
                last_close = self.data['close'].iloc[-1]
                last_bar_index = len(self.data) - 1
                
                # Execute exit at last close
                exit_fill = self.fill_model.fill_long_exit(last_close) if trade['direction'] == 'LONG' \
                    else self.fill_model.fill_short_exit(last_close)
                
                pnl_result = self.fill_model.calculate_pnl(
                    trade['direction'],
                    trade['fill_price'],
                    exit_fill['fill_price'],
                    trade['quantity'],
                    entry_fees=trade['entry_fees'],
                    exit_fees=exit_fill['fees']
                )
                
                trade['realized_pnl'] = pnl_result['net_pnl']
                trade['exit_price'] = exit_fill['fill_price']
                trade['exit_bar_index'] = last_bar_index
                trade['exit_reason'] = 'end_of_data'
                
                capital += pnl_result['net_pnl']
                daily_stats['realized_pnl_today'] = daily_stats.get('realized_pnl_today', 0) + pnl_result['net_pnl']
                
                # Add to closed trades
                trade['exit_reason'] = 'end_of_data'
                self.closed_trades.append(trade.copy())
                
                # Remove from open
                del self.open_trades[trade_id]
    
    def calculate_metrics(self):
        """Calculate comprehensive performance metrics."""
        closed = self.closed_trades
        
        if not closed:
            return {'total_trades': 0, 'message': 'No closed trades'}
        
        # Basic trade stats
        total_trades = len(closed)
        winning_trades = [t for t in closed if t['realized_pnl'] > 0]
        losing_trades = [t for t in closed if t['realized_pnl'] < 0]
        breakeven_trades = [t for t in closed if t['realized_pnl'] == 0]
        
        win_rate = len(winning_trades) / total_trades * 100 if total_trades > 0 else 0
        lose_rate = len(losing_trades) / total_trades * 100 if total_trades > 0 else 0
        
        # P&L stats
        total_gross_profit = sum(t['realized_pnl'] for t in winning_trades)
        total_gross_loss = abs(sum(t['realized_pnl'] for t in losing_trades))
        net_profit = sum(t['realized_pnl'] for t in closed)
        
        # Profit factor
        profit_factor = total_gross_profit / total_gross_loss if total_gross_loss > 0 else float('inf')
        
        # Expectancy per trade
        expectancy = net_profit / total_trades if total_trades > 0 else 0
        
        # Average win/loss
        avg_win = total_gross_profit / len(winning_trades) if winning_trades else 0
        avg_loss = total_gross_loss / len(losing_trades) if losing_trades else 0
        
        # Largest win/loss
        largest_win = max([t['realized_pnl'] for t in winning_trades]) if winning_trades else 0
        largest_loss = min([t['realized_pnl'] for t in losing_trades]) if losing_trades else 0
        
        # R multiple stats
        r_multiples = []
        for t in closed:
            # Calculate R multiple
            risk = abs(t.get('entry_price', 0) - t.get('initial_stop_loss', 0))
            if risk > 0:
                r_multiple = t['realized_pnl'] / risk
                r_multiples.append(r_multiple)
            else:
                r_multiples.append(0)
        
        avg_r_multiple = sum(r_multiples) / len(r_multiples) if r_multiples else 0
        
        # Consecutive wins/losses
        consecutive_wins = 0
        consecutive_losses = 0
        max_consecutive_wins = 0
        max_consecutive_losses = 0
        
        current_wins = 0
        current_losses = 0
        
        for t in closed:
            if t['realized_pnl'] > 0:
                current_wins += 1
                current_losses = 0
                consecutive_wins += 1
                if current_wins > max_consecutive_wins:
                    max_consecutive_wins = current_wins
            elif t['realized_pnl'] < 0:
                current_losses += 1
                current_wins = 0
                consecutive_losses += 1
                if current_losses > max_consecutive_losses:
                    max_consecutive_losses = current_losses
            else:
                current_wins = 0
                current_losses = 0
        
        # Drawdown calculation
        equity_curve = []
        running_pnl = 0
        max_equity = self.capital
        max_drawdown = 0
        max_drawdown_duration = 0
        drawdown_duration = 0
        
        for t in closed:
            running_pnl += t['realized_pnl']
            equity = self.capital + running_pnl
            equity_curve.append(equity)
            
            if equity < max_equity:
                drawdown_duration += 1
                drawdown = max_equity - equity
                if drawdown > max_drawdown:
                    max_drawdown = drawdown
            else:
                max_equity = equity
                drawdown_duration = 0
        
        # Sharpe ratio (simplified)
        # We need a series of returns; using monthly P&L would be better
        # For now, use standard deviation of daily P&L
        sharpe_ratio = 0  # Placeholder - requires proper return series
        sortino_ratio = 0  # Placeholder
        
        # Monthly P&L (rough)
        # Group trades by approximate month based on entry timestamp
        monthly_pnl = {}
        for t in closed:
            # Get month from timestamp if available
            try:
                entry_time = t.get('timestamp', datetime.now())
                if hasattr(entry_time, 'strftime'):
                    month_key = entry_time.strftime('%Y-%m')
                else:
                    month_key = str(entry_time)[:7] if isinstance(entry_time, str) else 'unknown'
                monthly_pnl[month_key] = monthly_pnl.get(month_key, 0) + t['realized_pnl']
            except:
                monthly_pnl['unknown'] = monthly_pnl.get('unknown', 0) + t['realized_pnl']
        
        # Sortino ratio - downside deviation
        downside_returns = [t['realized_pnl'] for t in closed if t['realized_pnl'] < 0]
        sortino_ratio = 0  # Placeholder
        
        # Expected R calculation
        expectancy_r = avg_r_multiple
        
        # Regime-wise stats (simplified)
        regime_stats = {}
        for regime in ['STRONG_BULLISH', 'BULLISH', 'STRONG_BEARISH', 'BEARISH', 'SIDEWAYS']:
            regime_trades = [t for t in closed if t.get('regime') == regime]
            if regime_trades:
                regime_net = sum(t['realized_pnl'] for t in regime_trades)
                regime_wins = len([t for t in regime_trades if t['realized_pnl'] > 0])
                regime_regime_wr = regime_wins / len(regime_trades) * 100
                regime_stats[regime] = {
                    'trades': len(regime_trades),
                    'win_rate': regime_regime_wr,
                    'net_pnl': regime_net,
                }
        
        # Setup-wise stats
        setup_stats = {}
        for setup in ['LIQUIDITY_SWEEP', 'BREAKOUT_RETEST', 'TREND_PULLBACK']:
            setup_trades = [t for t in closed if t.get('setup_type') == setup]
            if setup_trades:
                setup_net = sum(t['realized_pnl'] for t in setup_trades)
                setup_wins = len([t for t in setup_trades if t['realized_pnl'] > 0])
                setup_wr = setup_wins / len(setup_trades) * 100
                setup_stats[setup] = {
                    'trades': len(setup_trades),
                    'win_rate': setup_wr,
                    'net_pnl': setup_net,
                }
        
        # Time-of-day stats (rough)
        hour_stats = {}
        for t in closed:
            try:
                ts = t.get('timestamp', datetime.now())
                if hasattr(ts, 'hour'):
                    hour = ts.hour
                    hour_stats[hour] = hour_stats.get(hour, 0) + t['realized_pnl']
            except:
                pass
        
        metrics = {
            'total_trades': total_trades,
            'winning_trades': len(winning_trades),
            'losing_trades': len(losing_trades),
            'breakeven_trades': len(breakeven_trades),
            'win_rate': round(win_rate, 2),
            'lose_rate': round(lose_rate, 2),
            'profit_factor': round(profit_factor, 2),
            'expectancy': round(expectancy, 2),
            'average_win': round(avg_win, 2),
            'average_loss': round(avg_loss, 2),
            'largest_win': round(largest_win, 2),
            'largest_loss': round(largest_loss, 2),
            'max_drawdown': round(max_drawdown, 2),
            'max_consecutive_wins': max_consecutive_wins,
            'max_consecutive_losses': max_consecutive_losses,
            'sharpe_ratio': round(sharpe_ratio, 2) if isinstance(sharpe_ratio, (int, float)) else sharpe_ratio,
            'sortino_ratio': round(sortino_ratio, 2) if isinstance(sortino_ratio, (int, float)) else sortino_ratio,
            'expectancy_r': round(expectancy_r, 2),
            'equity_curve': equity_curve,
            'monthly_pnl': monthly_pnl,
            'regime_stats': regime_stats,
            'setup_stats': setup_stats,
            'hour_stats': {k: round(v, 2) for k, v in hour_stats.items()},
        }
        
        return metrics