"""Paper trading engine — real broker candles, internal simulated execution.

Uses the same :class:`~backtesting.engine.BacktestEngine` strategy logic as
backtests and (when authorized) live trading. Only the execution adapter is
different: every order goes to :class:`~execution.paper_broker.PaperBroker`,
which cannot reach a broker.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

import pandas as pd

from backtesting.engine import BacktestEngine
from broker.connection_manager import BrokerConnectionManager
from broker.models import BrokerName, TradingMode
from modes.mode_manager import ModeManager

from .models import ExecutionIntent, OrderSide, OrderType
from .paper_broker import PaperBroker

logger = logging.getLogger(__name__)


def candles_to_frame(candles) -> pd.DataFrame:
    """Convert broker Candle objects into the OHLCV frame the engine expects."""
    rows = [c.as_dict() for c in candles]
    if not rows:
        return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'])
    frame = pd.DataFrame(rows).set_index('timestamp')
    frame.index = pd.to_datetime(frame.index, utc=True).tz_convert('Asia/Kolkata')
    return frame.sort_index()


class PaperTradingEngine:
    """Drives paper trades from real broker market data."""

    def __init__(self, connections: BrokerConnectionManager, broker: BrokerName,
                 account_id: str, mode_manager: ModeManager,
                 capital: float = 100000.0, config: Optional[Dict[str, Any]] = None):
        self.connections = connections
        self.broker = broker
        self.account_id = account_id
        self.mode_manager = mode_manager
        self.config = dict(config or {})
        self.paper = PaperBroker(
            mode_manager, capital,
            config=self.config.get('paper', {}),
        )
        self.strategy_config = dict(self.config.get('strategy', {}))
        self.risk_config = dict(self.config.get('risk', {}))
        self.last_processed_timestamp: Optional[datetime] = None
        self.latest_signal: Optional[Dict[str, Any]] = None
        self.latest_quote: Dict[str, Any] = {}
        self.market_data: Dict[str, pd.DataFrame] = {}
        self.errors: List[str] = []

    # -------------------------------------------------------- market data
    def fetch_real_data(self, lookback_days: int = 10) -> None:
        """Fetch real 5m/15m/60m candles from the connected broker."""
        self.mode_manager.assert_mode(TradingMode.PAPER, 'PaperTradingEngine')
        end = datetime.now()
        start = end - timedelta(days=lookback_days)
        self.errors = []
        for label, interval in (('5m', '5m'), ('15m', '15m'), ('60m', '60m')):
            try:
                candles = self.connections.fetch_candles(
                    self.broker, self.account_id, interval, start, end)
                self.market_data[label] = candles_to_frame(candles)
            except Exception as exc:
                self.market_data[label] = pd.DataFrame()
                self.errors.append(f'{label} data: {type(exc).__name__}')
        try:
            self.latest_quote = self.connections.fetch_quote(
                self.broker, self.account_id)
        except Exception as exc:
            self.latest_quote = {}
            self.errors.append(f'quote: {type(exc).__name__}')

    # ------------------------------------------------------------ signals
    def _generate_latest_signal(self) -> Optional[Dict[str, Any]]:
        frame = self.market_data.get('5m')
        if frame is None or frame.empty or len(frame) < 60:
            return None
        engine = BacktestEngine(
            frame.copy(), self.strategy_config, self.risk_config,
            capital=self.paper.initial_capital,
        )
        engine.calculate_indicators()
        signals = engine.generate_signals()
        if not signals:
            return None
        latest_ts = frame.index[-1]
        # A signal is tradable only when it belongs to the newest completed
        # candle. Stale signals are never replayed as fresh entries.
        signal = None
        for candidate in reversed(signals):
            if pd.Timestamp(candidate.timestamp) == latest_ts:
                signal = candidate
                break
        if signal is None:
            return None
        data = signal.to_dict()
        data['atr'] = float(frame['atr'].iloc[-1]) if 'atr' in frame else 0.0
        return data

    # -------------------------------------------------------------- cycle
    def refresh(self, lookback_days: int = 10) -> Dict[str, Any]:
        """One data/strategy/execution cycle on newly *completed* candles."""
        self.mode_manager.assert_mode(TradingMode.PAPER, 'PaperTradingEngine')
        self.fetch_real_data(lookback_days)

        frame = self.market_data.get('5m')
        if frame is None or frame.empty:
            return self.snapshot()

        last_ts = frame.index[-1]
        # Only act on a candle that has completed and not been processed.
        now = pd.Timestamp.now(tz='Asia/Kolkata')
        completed = last_ts + pd.Timedelta(minutes=5) <= now
        new_bar = self.last_processed_timestamp is None or last_ts > self.last_processed_timestamp

        if completed and new_bar:
            self.latest_signal = self._generate_latest_signal()
        signal = self.latest_signal

        bar = {
            'open': float(frame.iloc[-1]['open']),
            'high': float(frame.iloc[-1]['high']),
            'low': float(frame.iloc[-1]['low']),
            'close': float(frame.iloc[-1]['close']),
            'volume': float(frame.iloc[-1]['volume']),
        }
        atr = signal.get('atr') if signal else None

        # Protective exits are evaluated on the newest real OHLC before any
        # new entry is considered. This prevents a same-bar entry from being
        # stopped out by a wick that formed before the entry existed.
        events = self.paper.process_bar(
            bar, last_ts.to_pydatetime(),
            trailing_mode=self.config.get('paper', {}).get('trailing_mode', 'hybrid'),
            atr=atr,
        )

        exited_this_bar = any(event.get('reason') in ('STOP_LOSS', 'TARGET')
                              for event in events)
        if (completed and new_bar and signal and
                signal.get('direction') in ('LONG', 'SHORT') and
                not self.paper.positions and not exited_this_bar):
            entry = bar['close']
            risk_distance = (signal.get('atr') or entry * 0.005) * self.strategy_config.get(
                'sl_atr_multiplier', 1.5)
            stop = (entry - risk_distance if signal['direction'] == 'LONG'
                    else entry + risk_distance)
            reward = risk_distance * self.risk_config.get('min_risk_reward', 1.5)
            target = (entry + reward if signal['direction'] == 'LONG'
                      else entry - reward)
            intent = ExecutionIntent(
                symbol=self.connections.default_symbol,
                exchange=self.connections.default_exchange,
                side=(OrderSide.BUY if signal['direction'] == 'LONG' else OrderSide.SELL),
                quantity=int(self.risk_config.get('quantity', 75)),
                order_type=OrderType.MARKET,
                stop_loss=stop,
                target=target,
                setup_type=str(signal.get('setup_type', '')),
                reason=f"score={signal.get('setup_score')} regime={signal.get('market_regime')}",
                mode='PAPER',
            )
            try:
                self.paper.place_entry(intent, entry, last_ts.to_pydatetime())
            except ValueError as exc:
                self.errors.append(f'Paper entry rejected: {exc}')

        self.last_processed_timestamp = last_ts.to_pydatetime()
        return self.snapshot(events)

    # ----------------------------------------------------------- reporting
    def snapshot(self, events: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
        prices = {}
        frame = self.market_data.get('5m')
        if frame is not None and not frame.empty:
            prices[self.connections.default_symbol] = float(frame.iloc[-1]['close'])
        result = self.paper.snapshot(prices)
        result.update({
            'latest_signal': self.latest_signal,
            'latest_quote': self.latest_quote,
            'data_errors': list(self.errors),
            'events': events or [],
            'data_bars': {k: (0 if v.empty else len(v))
                          for k, v in self.market_data.items()},
            'mode': TradingMode.PAPER.value,
        })
        return result
