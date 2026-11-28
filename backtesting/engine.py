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
import json
import logging
import uuid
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
        # Config uses fractions (0.18 == 18%, 0.001 == 0.1%). Accept display
        # percentages as well without silently charging 100x too little.
        self.gst = gst / 100.0 if gst > 0.01 else gst
        self.stt = stt / 100.0 if stt > 0.01 else stt

    def _base_fee(self, price, sell_side):
        """Brokerage, exchange fee and applicable Indian transaction taxes."""
        fee = self.brokerage + self.exchange_fee + (self.brokerage * self.gst)
        # Intraday equity STT is levied on the sell side only.
        if sell_side:
            fee += price * self.stt
        return fee

    def fill_long_entry(self, entry_price, slippage_override=None):
        """Fill a long entry order.
        
        For long: we buy at (entry_price + slippage)
        Slippage moves price against us.
        """
        slippage = slippage_override if slippage_override is not None else self.slippage_pct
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
        
        # Entry is a buy for a long trade: no intraday STT on the buy side.
        entry_fees = self._base_fee(fill_price, sell_side=False)
        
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
        slippage = slippage_override if slippage_override is not None else self.slippage_pct
        
        if self.mode == 'conservative':
            # Fill at bid (lower than mid) = worse exit
            fill_price = exit_price * (1 - slippage)
        elif self.mode == 'standard':
            fill_price = exit_price * (1 - self.slippage_pct)
        else:  # optimistic
            fill_price = exit_price
        
        # Long exit is a sell: intraday STT applies.
        exit_fees = self._base_fee(fill_price, sell_side=True)
        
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
        slippage = slippage_override if slippage_override is not None else self.slippage_pct
        
        if self.mode == 'conservative':
            # Fill at bid (lower) for short = we sell higher = better?
            # Actually for short entry: worst case is we buy back at higher price
            # Short entry: sell at ask price, slippage means worse ask price
            fill_price = entry_price * (1 - slippage)  # Sell lower = worse for short
        elif self.mode == 'standard':
            fill_price = entry_price * (1 - self.slippage_pct)
        else:  # optimistic
            fill_price = entry_price
        
        # Short entry is a sell: intraday STT applies.
        entry_fees = self._base_fee(fill_price, sell_side=True)
        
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
        slippage = slippage_override if slippage_override is not None else self.slippage_pct
        
        if self.mode == 'conservative':
            # Fill at ask (higher) for short = we buy back at higher price = worse
            fill_price = exit_price * (1 + slippage)
        elif self.mode == 'standard':
            fill_price = exit_price * (1 + self.slippage_pct)
        else:  # optimistic
            fill_price = exit_price
        
        # Short exit is a buy: no intraday STT on the buy side.
        exit_fees = self._base_fee(fill_price, sell_side=False)
        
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
        self.data = data.copy()
        self.config = config or {}
        self.risk_config = risk_config or {}
        self.capital = float(capital)

        # All trading parameters come from config/risk config. The defaults below
        # only apply to direct programmatic use of the engine.
        self.lot_size = int(self.config.get('lot_size', self.risk_config.get('lot_size', 25)))
        self.lots = self.config.get('lots')
        self.lots = int(self.lots) if self.lots else None
        self.position_sizing = str(
            self.config.get('position_sizing', 'fixed_lots' if self.lots else 'risk')
        ).lower()
        self.tick_size = float(self.config.get('tick_size', self.risk_config.get('tick_size', 0.25)))

        # Initialize fill model from configured costs.
        self.fill_model = FillModel(
            mode=fill_model_mode,
            slippage_pct=float(self.config.get('slippage_pct', 0.001)),
            brokerage=float(self.config.get('brokerage', self.risk_config.get('brokerage_per_order', 10.0))),
            exchange_fee=float(self.config.get('exchange_fee', self.risk_config.get('exchange_fee_per_order', 5.0))),
            gst=float(self.config.get('gst', self.risk_config.get('gst_percentage', 0.18))),
            stt=float(self.config.get('stt', self.risk_config.get('stt_percentage', 0.001)))
        )

        # Strategy configuration
        self.sl_method = self.config.get('sl_method', 'ATR')
        self.atr_period = int(self.config.get('atr_period', 14))
        self.sl_atr_multiplier = float(self.config.get('sl_atr_multiplier', 1.2))
        self.min_risk_reward = float(self.config.get('min_risk_reward', self.risk_config.get('min_risk_reward', 1.5)))
        self.max_trades_per_day = int(self.config.get('max_trades_per_day', self.risk_config.get('max_trades_per_day', 3)))
        self.max_consecutive_losses = int(self.config.get('max_consecutive_losses', self.risk_config.get('max_consecutive_losses', 2)))
        self.risk_per_trade_pct = float(self.config.get('risk_per_trade', self.risk_config.get('risk_per_trade', 0.005)))
        self.daily_loss_limit_pct = float(self.config.get('daily_loss_limit', self.risk_config.get('daily_loss_limit', 0.01)))
        self.min_setup_score = float(self.config.get('min_setup_score', self.config.get('min_ai_score', 65)))
        self.trading_start = pd.Timestamp(self.config.get('trading_start', '09:30')).time()
        self.trading_end = pd.Timestamp(self.config.get('trading_end', '14:30')).time()
        self.entry_order_validity_bars = int(self.config.get('entry_order_validity_bars', 3))

        configured_setups = self.config.get('strategies') or self.config.get('enabled_strategies')
        self.strategy_filter = set(configured_setups) if configured_setups else set()
        self.direction_filter = str(self.config.get('direction_filter', 'BOTH')).upper()

        # Target / stop configuration
        self.target_mode = self.config.get('target_mode', 'hybrid')
        self.target_1r_pct = float(self.config.get('target_1r_pct', 50))
        self.partial_exit_pct = float(self.config.get('partial_exit_pct', 50)) / 100.0
        self.enable_trailing = bool(self.config.get('enable_trailing', True))
        self.trailing_mode = str(self.config.get('trailing_mode', 'ATR'))
        self.trailing_atr_multiplier = float(self.config.get('atr_trailing_multiplier', 1.5))
        self.breakeven_activate_at = float(self.config.get('breakeven_activate_at', 1.0))
        self.breakeven_offset = float(self.config.get('breakeven_offset', 0.0))

        # Provenance / reproducibility metadata.
        self.data_source = str(self.config.get('data_source', ''))
        self.data_version = str(self.config.get('data_version', ''))
        self.run_id = str(uuid.uuid4())
        self.run_timestamp = pd.Timestamp.now(tz='Asia/Kolkata').isoformat()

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

        if swing_low_price is None:
            return signals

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
        """Validate a signal against configured strategy and risk filters."""
        if signal.direction == 'NO_TRADE':
            return None

        if self.strategy_filter and signal.setup_type not in self.strategy_filter:
            logger.debug(f"Signal rejected: setup {signal.setup_type} not selected")
            return None

        if self.direction_filter == 'LONG_ONLY' and signal.direction != 'LONG':
            return None
        if self.direction_filter == 'SHORT_ONLY' and signal.direction != 'SHORT':
            return None

        if signal.setup_score < self.min_setup_score:
            logger.debug(f"Signal rejected: setup score {signal.setup_score} < {self.min_setup_score}")
            return None

        if signal.entry_price is None:
            return None

        if signal.initial_stop_loss is None:
            atr = self.data.iloc[bar_index]['atr'] if bar_index < len(self.data) else 1.0
            if not np.isfinite(atr) or atr <= 0:
                atr = self.tick_size
            if signal.direction == 'LONG':
                signal.initial_stop_loss = signal.entry_price - (self.sl_atr_multiplier * atr)
            else:
                signal.initial_stop_loss = signal.entry_price + (self.sl_atr_multiplier * atr)

        if signal.target_1 is None:
            risk = abs(signal.entry_price - signal.initial_stop_loss)
            signal.target_1 = (signal.entry_price + risk * self.min_risk_reward
                              if signal.direction == 'LONG'
                              else signal.entry_price - risk * self.min_risk_reward)
        if signal.target_2 is None:
            risk = abs(signal.entry_price - signal.initial_stop_loss)
            signal.target_2 = (signal.entry_price + risk * self.min_risk_reward * 2
                              if signal.direction == 'LONG'
                              else signal.entry_price - risk * self.min_risk_reward * 2)

        risk_points = abs(signal.entry_price - signal.initial_stop_loss)
        if risk_points <= 0:
            return None
        if signal.risk_reward is None:
            reward_points = abs(signal.target_1 - signal.entry_price)
            signal.risk_reward = reward_points / risk_points
        if signal.risk_reward < self.min_risk_reward:
            logger.debug(f"Signal rejected: R:R {signal.risk_reward:.2f} < {self.min_risk_reward}")
            return None

        # Long stops must sit below entry; short stops must sit above entry.
        if signal.direction == 'LONG' and signal.initial_stop_loss >= signal.entry_price:
            return None
        if signal.direction == 'SHORT' and signal.initial_stop_loss <= signal.entry_price:
            return None

        bar_time = self.data.index[bar_index] if bar_index < len(self.data) else self.data.index[0]
        if hasattr(bar_time, 'hour'):
            t = bar_time.time()
            if t < self.trading_start or t > self.trading_end:
                logger.debug(f"Signal rejected: outside trading hours {t}")
                return None

        return signal
    
    def execute_trade(self, signal, capital, daily_stats,
                      bar_index=None, entry_price_override=None):
        """Execute a validated signal when the next completed candle reaches it."""
        direction = signal.direction
        entry_price = float(entry_price_override or signal.entry_price)
        stop_loss = signal.initial_stop_loss
        target_1 = signal.target_1
        target_2 = signal.target_2
        setup_type = signal.setup_type
        regime = signal.market_regime

        # Historical daily limits are enforced by the engine, not by wall-clock
        # time in the risk guard.
        if daily_stats.get('entries_today', 0) >= self.max_trades_per_day:
            self.trades_rejected += 1
            return None
        if daily_stats.get('consecutive_losses', 0) >= self.max_consecutive_losses:
            self.trades_rejected += 1
            return None
        if daily_stats.get('realized_pnl_today', 0) <= -capital * self.daily_loss_limit_pct:
            self.trades_rejected += 1
            return None

        risk_pct = self.risk_per_trade_pct

        price_risk = abs(entry_price - stop_loss)
        if price_risk <= 0:
            logger.error("Zero price risk, cannot calculate quantity")
            return None

        if self.position_sizing == 'fixed_lots' and self.lots:
            # The dashboard's selected lots directly drive every P&L figure.
            lots = self.lots
            quantity = int(lots * self.lot_size)
        else:
            from trade_management.position_manager import PositionSizer
            sizer = PositionSizer({
                'capital': capital,
                'risk_per_trade': risk_pct,
                'lot_size': self.lot_size,
                'tick_size': self.tick_size,
                'brokerage_per_order': self.fill_model.brokerage,
                'exchange_fee_per_order': self.fill_model.exchange_fee,
            })
            risk_amount = capital * risk_pct
            raw_qty = risk_amount / price_risk
            lots = int(np.ceil(raw_qty / self.lot_size))
            quantity = lots * self.lot_size
            del sizer  # sizing is intentionally explicit and deterministic

        if quantity <= 0:
            return None
        actual_risk = quantity * price_risk

        # Validate with risk guard
        from risk.risk_manager import RiskGuard
        risk_guard = RiskGuard({
            'capital': capital,
            'risk_per_trade': risk_pct,
            'daily_loss_limit': self.daily_loss_limit_pct,
            'max_trades_per_day': self.max_trades_per_day,
            'max_consecutive_losses': self.max_consecutive_losses,
            'min_risk_reward': self.min_risk_reward,
        })

        entry_time = (self.data.index[bar_index] if bar_index is not None
                      and bar_index < len(self.data) else signal.timestamp)

        trade_plan_dict = {
            'direction': direction,
            'entry_price': entry_price,
            'initial_stop_loss': stop_loss,
            'risk_reward': signal.risk_reward or self.min_risk_reward,
            'quantity': quantity,
            'timestamp': entry_time,
        }

        daily_stats_copy = {
            'realized_pnl_today': daily_stats.get('realized_pnl_today', 0.0),
            'unrealized_pnl_open': daily_stats.get('unrealized_pnl_open', 0.0),
            'net_exposure': daily_stats.get('net_exposure', 0.0),
            'total_trades_today': daily_stats.get('entries_today', 0),
            'last_trade_was_loss': daily_stats.get('last_trade_was_loss', False),
        }
        
        # Fixed lots are an explicit user selection in a backtest. Sizing
        # heuristics must not veto them or lot changes would silently alter
        # trade selection. Hard risk limits stay fully enforced.
        fixed_lots = self.position_sizing == 'fixed_lots' and bool(self.lots)
        approved, reason = risk_guard.vet_trade(
            trade_plan_dict, daily_stats_copy,
            enforce_position_size=not fixed_lots,
            enforce_daily_loss_warning=not fixed_lots,
        )
        
        if not approved:
            logger.info(f"Trade rejected by risk engine: {reason}")
            self.trades_rejected += 1
            return None
        
        # Execute entry with direction-aware fill model.
        entry_fill = (self.fill_model.fill_long_entry(entry_price)
                      if direction == 'LONG'
                      else self.fill_model.fill_short_entry(entry_price))

        trade_id = f"bt_{self.trade_id_counter}"
        self.trade_id_counter += 1
        fill_price = entry_fill['fill_price']

        trade_details = {
            'trade_id': trade_id,
            'direction': direction,
            'setup_type': setup_type,
            'market_regime': regime,
            'regime': regime,
            'entry_price': entry_price,
            'fill_price': fill_price,
            'entry_slippage_per_unit': entry_fill['slippage_cost'],
            'entry_fees': entry_fill['fees'],
            'entry_total_cost': entry_fill['total_cost'],
            'entry_bar_index': bar_index,
            'entry_time': entry_time,
            'exit_bar_index': None,
            'exit_time': None,
            'lots': lots,
            'lot_size': self.lot_size,
            'quantity': quantity,
            'initial_quantity': quantity,
            'initial_stop_loss': stop_loss,
            'final_stop': stop_loss,
            'current_stop': stop_loss,
            'target_1': target_1,
            'target_2': target_2,
            'target': target_1,
            'risk_reward': signal.risk_reward or self.min_risk_reward,
            'ai_score': signal.setup_score,
            'setup_score': signal.setup_score,
            'initial_risk_amount': actual_risk,
            'supporting_evidence': signal.supporting_evidence,
            'conflicting_evidence': signal.conflicting_evidence,
            'invalidation_conditions': signal.invalidation_conditions,
            'highest_price_since_entry': fill_price,
            'lowest_price_since_entry': fill_price,
            'gross_pnl': 0.0,
            'realized_pnl': 0.0,
            'partial_pnl': 0.0,
            'partial_gross_pnl': 0.0,
            'partial_fees': 0.0,
            'partial_slippage': 0.0,
            'partial_exits': [],
            'fees': entry_fill['fees'],
            'slippage': entry_fill['slippage_cost'] * quantity,
            'total_costs': entry_fill['total_cost'],
            'exit_reason': None,
            'exit_price': None,
            'partial_exit': False,
            'breakeven_triggered': False,
            'trailing_active': False,
            'ambiguous_collision': False,
        }

        self.open_trades[trade_id] = trade_details
        self.daily_trades += 1
        daily_stats['entries_today'] = daily_stats.get('entries_today', 0) + 1

        logger.info(f"Trade {trade_id} entered: {direction} {quantity} units "
                     f"({lots} lots x {self.lot_size}) at {fill_price:.2f}, "
                     f"SL={stop_loss:.2f}, R:R={trade_details['risk_reward']:.2f}")
        return trade_details
    
    def process_bar_exits(self, bar, open_trades, capital, daily_stats):
        """Process exits for open trades against one completed candle."""
        closed_trade_ids = []

        for trade_id, trade in list(open_trades.items()):
            trade['highest_price_since_entry'] = max(
                trade['highest_price_since_entry'], bar.high)
            trade['lowest_price_since_entry'] = min(
                trade['lowest_price_since_entry'], bar.low)

            exit_reason = self._check_trade_exits(trade, bar)

            if exit_reason == 'partial_tp1':
                self._handle_partial_exit(trade, bar)
                continue

            if exit_reason:
                exit_fill = self._execute_exit(trade, bar, exit_reason)
                self._finalize_trade(trade, exit_fill, bar, exit_reason)
                capital += trade['realized_pnl']

                daily_stats['realized_pnl_today'] = (
                    daily_stats.get('realized_pnl_today', 0.0) + trade['realized_pnl'])
                daily_stats['closed_trades_today'] = (
                    daily_stats.get('closed_trades_today', 0) + 1)
                if trade['realized_pnl'] > 0:
                    daily_stats['winning_trades_today'] = (
                        daily_stats.get('winning_trades_today', 0) + 1)
                    daily_stats['consecutive_losses'] = 0
                    daily_stats['last_trade_was_loss'] = False
                elif trade['realized_pnl'] < 0:
                    daily_stats['consecutive_losses'] = (
                        daily_stats.get('consecutive_losses', 0) + 1)
                    daily_stats['last_trade_was_loss'] = True

                self.closed_trades.append(trade.copy())
                closed_trade_ids.append(trade_id)
            else:
                # Update the trailing stop only after checking the completed bar,
                # so a stop derived from this bar cannot retroactively fill here.
                self._update_trailing_stop(trade, bar)

        for trade_id in closed_trade_ids:
            open_trades.pop(trade_id, None)
        return capital

    def _check_trade_exits(self, trade, bar):
        """Determine exit priority using conservative intrabar collision rules."""
        direction = trade['direction']
        high, low = bar.high, bar.low
        stop_level = (trade['current_stop'] if trade['trailing_active']
                      else trade['initial_stop_loss'])

        if direction == 'LONG':
            sl_hit = low <= stop_level
            tp_1_hit = high >= trade['target_1']
            tp_2_hit = high >= trade['target_2']
            trailing_hit = trade['trailing_active'] and low <= trade['current_stop']
        else:
            sl_hit = high >= stop_level
            tp_1_hit = low <= trade['target_1']
            tp_2_hit = low <= trade['target_2']
            trailing_hit = trade['trailing_active'] and high >= trade['current_stop']

        outcome, ambiguous = IntrabarCollisionHandler.determine_outcome(
            sl_hit, tp_1_hit or tp_2_hit, direction,
            stop_level, trade['target_1'], bar.close)
        if ambiguous:
            trade['ambiguous_collision'] = True
            return 'stop_loss_hit_first'

        if sl_hit:
            return 'stop_loss'
        if trailing_hit:
            return 'trailing_stop'
        if tp_2_hit:
            return 'target_2'
        if tp_1_hit:
            return 'target_1' if trade.get('partial_exit') else 'partial_tp1'
        return None

    def _resolve_exit_level(self, trade, bar, exit_reason):
        """Choose a conservative fill level, including gap-through handling."""
        if exit_reason == 'end_of_data':
            return bar.close

        if exit_reason in ('stop_loss', 'stop_loss_hit_first'):
            level = (trade['current_stop'] if trade['trailing_active']
                     else trade['initial_stop_loss'])
            adverse_exit = True
        elif exit_reason == 'trailing_stop':
            level = trade['current_stop']
            adverse_exit = True
        elif exit_reason == 'target_1':
            level = trade['target_1']
            adverse_exit = False
        elif exit_reason == 'target_2':
            level = trade['target_2']
            adverse_exit = False
        elif exit_reason == 'partial_tp1':
            level = trade['target_1']
            adverse_exit = False
        else:
            return bar.close

        # Adverse exits fill at the worse of open/level. Profitable limit exits
        # fill at the better of open/level, but never assume a better price than
        # the candle actually traded.
        if trade['direction'] == 'LONG':
            return min(bar.open, level) if adverse_exit else max(bar.open, level)
        return max(bar.open, level) if adverse_exit else min(bar.open, level)

    def _execute_exit(self, trade, bar, exit_reason):
        """Execute a trade exit with direction-aware fill modeling."""
        exit_price_level = self._resolve_exit_level(trade, bar, exit_reason)
        if trade['direction'] == 'LONG':
            return self.fill_model.fill_long_exit(exit_price_level)
        return self.fill_model.fill_short_exit(exit_price_level)

    def _handle_partial_exit(self, trade, bar):
        """Book the configured partial exit and trail the remainder."""
        exit_fill = self._execute_exit(trade, bar, 'partial_tp1')
        partial_qty = trade['quantity'] * self.partial_exit_pct
        pnl = self.fill_model.calculate_pnl(
            trade['direction'], trade['fill_price'], exit_fill['fill_price'],
            partial_qty, entry_fees=0.0, exit_fees=exit_fill['fees'])

        trade['partial_pnl'] += pnl['net_pnl']
        trade['partial_gross_pnl'] += pnl['gross_pnl']
        trade['partial_fees'] += exit_fill['fees']
        trade['partial_slippage'] += exit_fill['slippage_cost'] * partial_qty
        trade['partial_exits'].append({
            'time': bar.timestamp,
            'price': exit_fill['fill_price'],
            'quantity': partial_qty,
            'net_pnl': pnl['net_pnl'],
            'reason': 'partial_tp1',
        })
        trade['quantity'] -= partial_qty
        trade['partial_exit'] = True

        if self.enable_trailing:
            trade['trailing_active'] = True
            trade['current_stop'] = self._trailing_candidate(trade, bar)

    def _trailing_candidate(self, trade, bar):
        """Compute a trailing stop from data available up to this bar only."""
        risk_points = abs(trade['fill_price'] - trade['initial_stop_loss'])
        if risk_points <= 0:
            return trade['current_stop']

        if trade['direction'] == 'LONG':
            breakeven = trade['fill_price'] + self.breakeven_offset * risk_points
        else:
            breakeven = trade['fill_price'] - self.breakeven_offset * risk_points

        history = self.data.iloc[:bar.bar_index + 1] if 0 <= bar.bar_index < len(self.data) else self.data
        candidate = breakeven
        if self.trailing_mode in ('ATR', 'Hybrid', 'ATR Trailing'):
            atr = self._last_atr(history)
            if atr > 0:
                candidate = (bar.high - atr * self.trailing_atr_multiplier
                             if trade['direction'] == 'LONG'
                             else bar.low + atr * self.trailing_atr_multiplier)
        elif self.trailing_mode == 'Swing' and len(history) >= 10:
            recent = history.tail(10)
            candidate = (recent['low'].min() if trade['direction'] == 'LONG'
                         else recent['high'].max())

        if trade['direction'] == 'LONG':
            return max(breakeven, candidate)
        return min(breakeven, candidate)

    def _update_trailing_stop(self, trade, bar):
        """Activate/move the trailing stop after a favourable completed bar."""
        if not self.enable_trailing or trade.get('partial_exit'):
            return

        risk_points = abs(trade['fill_price'] - trade['initial_stop_loss'])
        if risk_points <= 0:
            return
        favourable_r = ((bar.high - trade['fill_price']) / risk_points
                        if trade['direction'] == 'LONG'
                        else (trade['fill_price'] - bar.low) / risk_points)
        if favourable_r < self.breakeven_activate_at:
            return

        candidate = self._trailing_candidate(trade, bar)
        if trade['direction'] == 'LONG':
            trade['current_stop'] = max(trade['current_stop'], candidate)
        else:
            trade['current_stop'] = min(trade['current_stop'], candidate)
        trade['trailing_active'] = True
        trade['breakeven_triggered'] = True

    def _finalize_trade(self, trade, exit_fill, bar, exit_reason):
        """Calculate final gross/net P&L and enrich the closed trade record."""
        remaining_qty = trade['quantity']
        pnl = self.fill_model.calculate_pnl(
            trade['direction'], trade['fill_price'], exit_fill['fill_price'],
            remaining_qty, entry_fees=trade['entry_fees'],
            exit_fees=exit_fill['fees'])

        gross_pnl = trade.get('partial_gross_pnl', 0.0) + pnl['gross_pnl']
        net_pnl = trade.get('partial_pnl', 0.0) + pnl['net_pnl']
        total_fees = trade['entry_fees'] + trade.get('partial_fees', 0.0) + exit_fill['fees']
        slippage_amount = (trade.get('slippage', 0.0)
                           + exit_fill['slippage_cost'] * remaining_qty)

        trade.update({
            'gross_pnl': gross_pnl,
            'realized_pnl': net_pnl,
            'net_pnl': net_pnl,
            'fees': total_fees,
            'slippage': slippage_amount,
            'total_costs': total_fees + slippage_amount,
            'exit_price': exit_fill['fill_price'],
            'exit_bar_index': bar.bar_index,
            'exit_time': bar.timestamp,
            'final_stop': trade['current_stop'],
            'exit_reason': exit_reason,
            'holding_minutes': (
                (bar.timestamp - trade['entry_time']).total_seconds() / 60.0
                if trade.get('entry_time') is not None else 0.0),
            'r_multiple': (
                net_pnl / trade['initial_risk_amount']
                if trade.get('initial_risk_amount', 0) > 0 else 0.0),
            # Partial exits reduce the live position; reporting keeps the
            # originally selected quantity so lot-based results stay legible.
            'quantity': trade.get('initial_quantity', trade['quantity']),
        })

    def _close_trades_at_bar(self, bar, open_trades, capital, daily_stats, reason):
        """Flatten all open trades at a completed bar (no overnight positions)."""
        for trade_id, trade in list(open_trades.items()):
            exit_fill = self._execute_exit(trade, bar, reason)
            self._finalize_trade(trade, exit_fill, bar, reason)
            capital += trade['realized_pnl']
            daily_stats['realized_pnl_today'] = (
                daily_stats.get('realized_pnl_today', 0.0) + trade['realized_pnl'])
            self.closed_trades.append(trade.copy())
            open_trades.pop(trade_id, None)
        return capital

    def run_backtest(self):
        """Run the complete chronological, no-look-ahead backtest."""
        try:
            self.validate_data()
            missing = self.detect_missing_candles()
            self.calculate_indicators()
            signals = self.generate_signals()

            signals_by_time = defaultdict(list)
            for signal in signals:
                signals_by_time[signal.timestamp].append(signal)

            capital = self.capital
            daily_stats = {
                'realized_pnl_today': 0.0,
                'unrealized_pnl_open': 0.0,
                'entries_today': 0,
                'closed_trades_today': 0,
                'winning_trades_today': 0,
                'consecutive_losses': 0,
                'last_trade_was_loss': False,
                'net_exposure': 0.0,
            }
            self.daily_start_date = self.data.index[0].date() if len(self.data) else None

            pending_entries = []
            used_signal_ids = set()

            for i in range(len(self.data)):
                row = self.data.iloc[i]
                bar = BarEvent(
                    timestamp=self.data.index[i],
                    open_price=row['open'], high=row['high'], low=row['low'],
                    close=row['close'], volume=row['volume'],
                    bar_index=i, total_bars=len(self.data))

                bar_date = bar.timestamp.date()
                if bar_date != self.daily_start_date:
                    self.daily_start_date = bar_date
                    daily_stats = {
                        'realized_pnl_today': 0.0,
                        'unrealized_pnl_open': 0.0,
                        'entries_today': 0,
                        'closed_trades_today': 0,
                        'winning_trades_today': 0,
                        'consecutive_losses': 0,
                        'last_trade_was_loss': False,
                        'net_exposure': 0.0,
                    }

                if i > 0:
                    capital = self.process_bar_exits(
                        bar, self.open_trades, capital, daily_stats)

                # Pending signals are filled only when a later completed candle
                # actually trades through the requested entry level.
                still_pending = []
                for pending in pending_entries:
                    signal = pending['signal']
                    age = i - pending['bar_index']
                    if age <= 0 or age > self.entry_order_validity_bars:
                        continue
                    entry_price = signal.entry_price
                    triggered = (bar.high >= entry_price if signal.direction == 'LONG'
                                 else bar.low <= entry_price)
                    if triggered:
                        trade = self.execute_trade(
                            signal, capital, daily_stats,
                            bar_index=i, entry_price_override=entry_price)
                        if trade is not None:
                            used_signal_ids.add(id(signal))
                            continue
                    still_pending.append(pending)
                pending_entries = still_pending

                for signal in signals_by_time.get(bar.timestamp, []):
                    if id(signal) not in used_signal_ids and signal.entry_price is not None:
                        pending_entries.append({
                            'signal': signal,
                            'bar_index': i,
                            'time': bar.timestamp,
                        })

                is_last_bar = i == len(self.data) - 1
                next_is_new_day = (
                    not is_last_bar
                    and self.data.index[i + 1].date() != bar_date)
                if is_last_bar or next_is_new_day:
                    capital = self._close_trades_at_bar(
                        bar, self.open_trades, capital, daily_stats, 'end_of_day')

                daily_stats['net_pnl_today'] = (
                    daily_stats.get('realized_pnl_today', 0.0)
                    + daily_stats.get('unrealized_pnl_open', 0.0))

            metrics = self.calculate_metrics()
            source = self.data_source
            if not source and 'data_source' in self.data.columns:
                values = self.data['data_source'].dropna().astype(str).unique().tolist()
                source = ','.join(values) if values else 'unknown'

            dates = self.data.index
            return {
                'success': True,
                'metrics': self._json_safe(metrics),
                'trades': [self._json_safe(dict(t)) for t in self.closed_trades],
                'trade_count': len(self.closed_trades),
                'signals_generated': self.signals_generated,
                'trades_entered': len(self.closed_trades) + self.trades_rejected,
                'trades_rejected': self.trades_rejected,
                'data_quality': {
                    'missing_candles': missing,
                    'data_points': len(self.data),
                    'data_source': source or 'unknown',
                    'data_version': self.data_version,
                    'start': dates[0].isoformat() if len(dates) else None,
                    'end': dates[-1].isoformat() if len(dates) else None,
                    'trading_days': int(dates.normalize().nunique()) if len(dates) else 0,
                },
                'config': self._config_snapshot(),
                'run_id': self.run_id,
                'run_timestamp': self.run_timestamp,
            }

        except Exception as exc:
            logger.error(f"Backtest failed: {exc}", exc_info=True)
            return {
                'success': False,
                'error': str(exc),
                'metrics': {},
                'trades': [],
                'run_id': self.run_id,
                'run_timestamp': self.run_timestamp,
            }

    @staticmethod
    def _json_safe(value):
        """Convert numpy/pandas scalars into plain JSON-friendly values."""
        if isinstance(value, dict):
            return {str(key): BacktestEngine._json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [BacktestEngine._json_safe(item) for item in value]
        if isinstance(value, np.integer):
            return int(value)
        if isinstance(value, np.floating):
            return float(value)
        if isinstance(value, (pd.Timestamp, datetime)):
            return value.isoformat()
        return value

    def _config_snapshot(self):
        """Return a JSON-serialisable snapshot of the effective configuration."""
        snapshot = dict(self.config)
        snapshot.update({
            'capital': self.capital,
            'lot_size': self.lot_size,
            'lots': self.lots,
            'position_sizing': self.position_sizing,
            'risk_config': dict(self.risk_config),
            'min_risk_reward': self.min_risk_reward,
            'min_setup_score': self.min_setup_score,
        })
        return json.loads(json.dumps(snapshot, default=str))

    def _close_remaining_trades(self, capital, daily_stats):
        """Backward-compatible wrapper; daily flattening now happens in run_backtest."""
        if self.data.empty:
            return capital
        last_row = self.data.iloc[-1]
        last_bar = BarEvent(
            timestamp=self.data.index[-1],
            open_price=last_row['open'], high=last_row['high'], low=last_row['low'],
            close=last_row['close'], volume=last_row['volume'],
            bar_index=len(self.data) - 1, total_bars=len(self.data))
        return self._close_trades_at_bar(
            last_bar, self.open_trades, capital, daily_stats, 'end_of_data')

    @staticmethod
    def _trade_time(trade, kind):
        """Return a timezone-aware Timestamp for a trade's entry or exit."""
        value = trade.get(kind)
        if value is None:
            value = trade.get('entry_bar_index' if kind == 'entry_time' else 'exit_bar_index')
        if isinstance(value, pd.Timestamp):
            return value
        if isinstance(value, datetime):
            return pd.Timestamp(value)
        if isinstance(value, str):
            try:
                return pd.Timestamp(value)
            except ValueError:
                return pd.Timestamp.now(tz='Asia/Kolkata')
        return pd.Timestamp.now(tz='Asia/Kolkata')

    @staticmethod
    def _group_stats(trades):
        """Reusable win-rate/P&L summary for a group of trades."""
        count = len(trades)
        if not count:
            return {
                'trades': 0, 'winning_trades': 0, 'losing_trades': 0,
                'win_rate': 0.0, 'net_pnl': 0.0, 'profit_factor': 0.0,
                'expectancy': 0.0, 'average_win': 0.0, 'average_loss': 0.0,
                'max_drawdown': 0.0,
            }
        wins = [t for t in trades if t['realized_pnl'] > 0]
        losses = [t for t in trades if t['realized_pnl'] < 0]
        # Gross figures are pre-cost P&L; net figures include fees/slippage.
        gross_profit = sum(float(t.get('gross_pnl', 0.0)) for t in wins)
        gross_loss = abs(sum(float(t.get('gross_pnl', 0.0)) for t in losses))
        net = sum(t['realized_pnl'] for t in trades)
        peak = 0.0
        running = 0.0
        drawdown = 0.0
        for trade in sorted(trades, key=lambda t: BacktestEngine._trade_time(t, 'exit_time')):
            running += trade['realized_pnl']
            peak = max(peak, running)
            drawdown = max(drawdown, peak - running)
        return {
            'trades': count,
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'win_rate': round(len(wins) / count * 100, 2),
            'net_pnl': round(net, 2),
            'profit_factor': round(gross_profit / gross_loss, 2) if gross_loss else float('inf'),
            'expectancy': round(net / count, 2),
            'average_win': round(sum(t['realized_pnl'] for t in wins) / len(wins), 2)
                           if wins else 0.0,
            'average_loss': round(abs(sum(t['realized_pnl'] for t in losses)) / len(losses), 2)
                            if losses else 0.0,
            'max_drawdown': round(drawdown, 2),
        }

    def calculate_metrics(self):
        """Calculate every KPI and analytics series from closed trades only."""
        closed = sorted(
            self.closed_trades,
            key=lambda t: self._trade_time(t, 'exit_time'))
        if not closed:
            return {
                'total_trades': 0, 'message': 'No closed trades',
                'net_profit': 0.0, 'return_pct': 0.0, 'ending_capital': self.capital,
                'equity_curve': [], 'equity_curve_detailed': [],
                'monthly_pnl': {}, 'setup_stats': {}, 'direction_stats': {},
                'time_of_day_stats': {}, 'trade_r_multiples': [],
                'total_costs': 0.0,
            }

        total_trades = len(closed)
        wins = [t for t in closed if t['realized_pnl'] > 0]
        losses = [t for t in closed if t['realized_pnl'] < 0]
        breakeven = [t for t in closed if t['realized_pnl'] == 0]

        # Gross profit/loss are before costs so they scale linearly with the
        # selected quantity. Profit factor uses these gross amounts while
        # expectancy and averages use realised (net) P&L.
        gross_profit = sum(float(t.get('gross_pnl', 0.0)) for t in wins)
        gross_loss = abs(sum(float(t.get('gross_pnl', 0.0)) for t in losses))
        net_profit = sum(t['realized_pnl'] for t in closed)
        total_costs = sum(t.get('total_costs', 0.0) for t in closed)
        total_fees = sum(t.get('fees', 0.0) for t in closed)
        total_slippage = sum(t.get('slippage', 0.0) for t in closed)

        r_multiples = [
            float(t.get('r_multiple', 0.0) or 0.0) for t in closed]
        planned_rr = [
            float(t.get('risk_reward', 0.0) or 0.0) for t in closed]

        # Chronological equity / drawdown series.
        equity_curve = []
        equity_detail = []
        running = self.capital
        peak = self.capital
        max_drawdown = 0.0
        max_drawdown_pct = 0.0
        for index, trade in enumerate(closed, start=1):
            running += trade['realized_pnl']
            peak = max(peak, running)
            drawdown = peak - running
            max_drawdown = max(max_drawdown, drawdown)
            drawdown_pct = drawdown / peak * 100 if peak else 0.0
            max_drawdown_pct = max(max_drawdown_pct, drawdown_pct)
            exit_time = self._trade_time(trade, 'exit_time')
            equity_curve.append(round(running, 2))
            equity_detail.append({
                'trade_number': index,
                'time': exit_time.isoformat(),
                'daily_pnl': round(trade['realized_pnl'], 2),
                'cumulative_pnl': round(running - self.capital, 2),
                'equity': round(running, 2),
                'drawdown': round(drawdown, 2),
                'drawdown_pct': round(drawdown_pct, 4),
            })

        # Daily returns drive Sharpe/Sortino (annualised with 252 sessions).
        daily_pnl = defaultdict(float)
        for trade in closed:
            day = self._trade_time(trade, 'exit_time').date()
            daily_pnl[day] += trade['realized_pnl']
        daily_returns = np.array(
            [value / self.capital for value in daily_pnl.values()], dtype=float)
        if len(daily_returns) > 1 and np.std(daily_returns, ddof=1) > 0:
            sharpe = float(np.mean(daily_returns) / np.std(daily_returns, ddof=1)
                           * np.sqrt(252))
        else:
            sharpe = 0.0
        downside = daily_returns[daily_returns < 0]
        downside_dev = float(np.sqrt(np.mean(np.square(downside)))) if len(downside) else 0.0
        if len(daily_returns) > 0 and downside_dev > 0:
            sortino = float(np.mean(daily_returns) / downside_dev * np.sqrt(252))
        else:
            sortino = 0.0

        monthly = defaultdict(lambda: {'net_pnl': 0.0, 'trades': 0})
        setups = defaultdict(list)
        directions = defaultdict(list)
        regimes = defaultdict(list)
        time_buckets = defaultdict(list)
        hour_stats = defaultdict(float)

        for trade in closed:
            exit_time = self._trade_time(trade, 'exit_time')
            month = exit_time.strftime('%Y-%m')
            monthly[month]['net_pnl'] += trade['realized_pnl']
            monthly[month]['trades'] += 1
            setups[str(trade.get('setup_type', 'UNKNOWN'))].append(trade)
            directions[str(trade.get('direction', 'UNKNOWN'))].append(trade)
            regimes[str(trade.get('regime', 'UNKNOWN'))].append(trade)
            hour_stats[int(exit_time.hour)] += trade['realized_pnl']
            bucket = self._time_bucket(exit_time)
            time_buckets[bucket].append(trade)

        monthly_pnl = {
            month: {
                'net_pnl': round(values['net_pnl'], 2),
                'trades': values['trades'],
                'return_pct': round(values['net_pnl'] / self.capital * 100, 4),
            }
            for month, values in sorted(monthly.items())
        }

        return {
            'total_trades': total_trades,
            'winning_trades': len(wins),
            'losing_trades': len(losses),
            'breakeven_trades': len(breakeven),
            'win_rate': round(len(wins) / total_trades * 100, 2),
            'lose_rate': round(len(losses) / total_trades * 100, 2),
            'profit_factor': round(gross_profit / gross_loss, 2) if gross_loss else float('inf'),
            'expectancy': round(net_profit / total_trades, 2),
            'expectancy_r': round(float(np.mean(r_multiples)), 3),
            'average_r': round(float(np.mean(r_multiples)), 3),
            'cumulative_r': round(float(np.sum(r_multiples)), 3),
            'average_rr': round(float(np.mean(planned_rr)), 2),
            'average_win': round(sum(t['realized_pnl'] for t in wins) / len(wins), 2)
                           if wins else 0.0,
            'average_loss': round(abs(sum(t['realized_pnl'] for t in losses)) / len(losses), 2)
                            if losses else 0.0,
            'largest_win': round(max((t['realized_pnl'] for t in wins), default=0.0), 2),
            'largest_loss': round(min((t['realized_pnl'] for t in losses), default=0.0), 2),
            'net_profit': round(net_profit, 2),
            'return_pct': round(net_profit / self.capital * 100, 4),
            'ending_capital': round(self.capital + net_profit, 2),
            'starting_capital': round(self.capital, 2),
            'total_costs': round(total_costs, 2),
            'total_fees': round(total_fees, 2),
            'total_slippage': round(total_slippage, 2),
            'gross_profit': round(gross_profit, 2),
            'gross_loss': round(gross_loss, 2),
            'max_drawdown': round(max_drawdown, 2),
            'max_drawdown_pct': round(max_drawdown_pct, 4),
            'sharpe_ratio': round(sharpe, 3),
            'sortino_ratio': round(sortino, 3),
            'max_consecutive_wins': self._max_streak(closed, winning=True),
            'max_consecutive_losses': self._max_streak(closed, winning=False),
            'equity_curve': equity_curve,
            'equity_curve_detailed': equity_detail,
            'monthly_pnl': monthly_pnl,
            'setup_stats': {key: self._group_stats(value) for key, value in setups.items()},
            'direction_stats': {key: self._group_stats(value) for key, value in directions.items()},
            'regime_stats': {key: self._group_stats(value) for key, value in regimes.items()},
            'time_of_day_stats': {key: self._group_stats(value) for key, value in time_buckets.items()},
            'hour_stats': {key: round(value, 2) for key, value in sorted(hour_stats.items())},
            'trade_r_multiples': [round(value, 3) for value in r_multiples],
        }

    @staticmethod
    def _max_streak(trades, winning):
        best = current = 0
        for trade in trades:
            is_win = trade['realized_pnl'] > 0
            if is_win == winning:
                current += 1
                best = max(best, current)
            else:
                current = 0
        return best

    @staticmethod
    def _time_bucket(timestamp):
        hour = timestamp.hour + timestamp.minute / 60.0
        buckets = [
            ('09:15-10:00', 9.25, 10.0),
            ('10:00-11:00', 10.0, 11.0),
            ('11:00-12:00', 11.0, 12.0),
            ('12:00-13:00', 12.0, 13.0),
            ('13:00-14:00', 13.0, 14.0),
            ('14:00-15:15', 14.0, 15.25),
        ]
        for label, start, end in buckets:
            if start <= hour < end:
                return label
        return 'Outside session'
