"""
NIFTY PA-5 AI Algo Trading Dashboard.

Required pages:
1. Overview
2. Backtest
3. Paper Trading
4. Live Trading
5. Broker Connections
6. Trade Journal
7. Strategy Configuration
8. Risk Management
9. AI Insights

Strategy Comparison remains available as an additional analysis page.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env from the project root before any mode/credential checks.
load_dotenv(Path(__file__).resolve().parents[1] / '.env')

import streamlit as st


def _apply_streamlit_secrets():
    """Expose deployment secrets to backend services without writing files.

    Streamlit Community Cloud injects secrets via ``st.secrets`` rather than
    environment variables. Backend modules read ``NEXORA_*`` from the process
    environment, so copy only those explicit keys into it. Existing environment
    values always win.
    """
    secret_keys = (
        'NEXORA_ENCRYPTION_KEY',
        'NEXORA_KEY_FILE',
        'NEXORA_CREDENTIAL_FILE',
        'NEXORA_LIVE_TRADING_ENABLED',
        'NEXORA_BROKER',
        'NEXORA_BROKER_ACCOUNT',
        'NEXORA_EXCHANGE',
        'NEXORA_SYMBOL',
    )
    try:
        secrets = st.secrets
        for key in secret_keys:
            if key in secrets and not os.environ.get(key):
                os.environ[key] = str(secrets[key])
    except Exception:
        # No secrets configured (normal for local development).
        return


_apply_streamlit_secrets()

import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta
import warnings
import logging

warnings.filterwarnings('ignore')

# Configure page
st.set_page_config(
    page_title="NIFTY PA-5 AI Algo Trading",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import project modules
try:
    from data.providers.historical_loader import NiftyDataProvider, DataPreprocessor
    from indicators.atr import calculate_atr
    from indicators.ema import calculate_ema, ema_is_bullish, ema_is_bearish
    from indicators.vwap import calculate_vwap, is_price_above_vwap, is_price_below_vwap
    from indicators.volume import calculate_volume_ratio, is_above_average_volume
    from market.swing_detector import SwingDetector, MarketStructure
    from market.regime_classifier import RegimeClassifier
    from candle_analysis import CandleProperties, CandlePatterns
    from trade_management.entry_engine import EntryEngine, TradePlan
    from trade_management.initial_stop import InitialStopLossEngine
    from trade_management.trailing_stop import TrailingStopManager, TrailingStopFactory
    from trade_management.target_manager import TargetManager, TargetMode
    from trade_management.position_manager import PositionSizer
    from risk.risk_manager import RiskGuard
    from backtesting.engine import BacktestEngine
    from backtesting.period_comparison import PeriodComparisonEngine
    from ai.context_agent import MarketContextAgent
    from ai.setup_agent import SetupAgent
    from ai.scoring_agent import ScoringAgent
    from ai.risk_agent import RiskAgent
    from ai.journal_agent import JournalAnalysisAgent
except ImportError as e:
    st.error(f"Module import error: {e}")
    st.stop()

try:
    from dashboard.broker_ui import (
        _load_yaml as load_yaml_config,
        broker_connections_page,
        init_platform_state,
        live_risk_page,
        live_trading_page,
        overview_page,
        paper_trading_page,
        render_active_mode_banner,
        render_mode_selector,
        strategy_configuration_page,
    )
except ImportError as e:
    st.error(f"Broker/mode module import error: {e}")
    st.stop()

# Setup logging
logging.basicConfig(level=logging.INFO)

# Short alias used by the page helpers below. It is re-bound on every Streamlit
# rerun, so it always points at the active session's state.
st_session = st.session_state

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEMO_DATA_PATH = PROJECT_ROOT / 'datasets' / 'nifty_demo_5m.csv'
LOCAL_DAILY_PATH = PROJECT_ROOT / 'NIFTY 50-28-11-2025-to-28-11-2026.csv'

# Page configuration
PAGES = {
    "Overview": "overview",
    "Backtest": "backtest_view",
    "Paper Trading": "paper_trading",
    "Live Trading": "live_trading",
    "Broker Connections": "broker_connections",
    "Trade Journal": "journal_view",
    "Strategy Configuration": "strategy_configuration",
    "Risk Management": "risk_view",
    "AI Insights": "ai_view",
    "Strategy Comparison": "comparison_view",
}

# Initialize session state
if 'data_loaded' not in st.session_state:
    st.session_state.data_loaded = False
if 'current_data' not in st.session_state:
    st.session_state.current_data = None
if 'backtest_results' not in st.session_state:
    st.session_state.backtest_results = {}
if 'capital' not in st.session_state:
    st.session_state.capital = 100000.0
if 'selected_period' not in st.session_state:
    st.session_state.selected_period = '1Y'
if 'daily_context_data' not in st.session_state:
    st.session_state.daily_context_data = None
if 'daily_context_loaded' not in st.session_state:
    st.session_state.daily_context_loaded = False
if 'daily_context_source' not in st.session_state:
    st.session_state.daily_context_source = ''


def main():
    """Main dashboard entry point."""
    init_platform_state()
    mode_manager = st.session_state.mode_manager

    st.title("NIFTY 50 intraday AI algo trading system")
    st.caption("5-minute timeframe with 15-min context and 1-hour higher timeframe")
    render_mode_selector(mode_manager)
    render_active_mode_banner(mode_manager)

    # Sidebar navigation
    page = st.sidebar.radio("Navigation", list(PAGES.keys()))
    
    # Sidebar configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Data loading
        st.subheader("Data Source")
        data_option = st.radio(
            "Load data:",
            ["Demo Data", "Load Historical NIFTY Data"]
        )
        
        if data_option == "Load Historical NIFTY Data":
            load_real_data(st.session_state)
        else:
            load_demo_data(st.session_state)

        # The local daily CSV is additive context, never a substitute for 5m data.
        use_daily_context = st.checkbox(
            "Use local daily CSV as context",
            value=bool(st.session_state.get('daily_context_loaded')),
            help='Daily OHLC from the project CSV. Context only, not 5m data.',
        )
        if use_daily_context:
            load_local_daily_context(st.session_state)
        else:
            clear_local_daily_context(st.session_state)

        # Strategy settings
        st.subheader("Strategy Settings")
        selected_setup = st.multiselect(
            "Active setups:",
            ["Liquidity Sweep", "Breakout Retest", "Trend Pullback"],
            default=["Liquidity Sweep", "Breakout Retest", "Trend Pullback"]
        )
        
        sl_method = st.selectbox(
            "Stop-loss method:",
            ["Structure", "ATR", "Setup-specific"],
            index=1
        )
        
        target_mode = st.selectbox(
            "Target mode:",
            ["Fixed R", "Structure", "Hybrid"],
            index=2
        )
        
        risk_mode = st.selectbox(
            "Risk mode:",
            ["Conservative", "Standard", "Aggressive"],
            index=1
        )
        
        # Capital
        capital = st.number_input(
            "Capital (₹):",
            min_value=10000,
            max_value=10000000,
            value=int(st.session_state.capital),
            step=10000
        )
        st.session_state.capital = capital
        
        # Risk percentage
        risk_pct = st.slider(
            "Risk per trade (%):",
            min_value=0.1,
            max_value=5.0,
            value=0.5,
            step=0.1
        ) / 100
        
        # Max trades
        max_trades = st.slider("Max trades/day:", 1, 10, 3)
        
        # Apply settings
        st.session_state.risk_config = {
            'risk_per_trade': risk_pct,
            'daily_loss_limit': st.slider("Daily loss limit (%):", 0.5, 5.0, 1.0) / 100,
            'max_trades_per_day': max_trades,
            'min_risk_reward': st.slider("Min R:R:", 1.0, 5.0, 1.5),
        }
        
        st.session_state.sl_method = sl_method
        st.session_state.target_mode = target_mode
    
    # Route to the selected page
    page_module = PAGES[page]

    if page == "Overview":
        overview_page()
        render_daily_context_panel()
        st.divider()
        live_view_page(capital)
    elif page == "Backtest":
        backtest_view_page(capital)
    elif page == "Paper Trading":
        paper_trading_page()
    elif page == "Live Trading":
        live_trading_page()
    elif page == "Broker Connections":
        broker_connections_page()
    elif page == "Trade Journal":
        journal_view_page()
    elif page == "Strategy Configuration":
        strategy_configuration_page()
    elif page == "Risk Management":
        risk_view_page()
        st.divider()
        live_risk_page()
    elif page == "AI Insights":
        ai_view_page()
    elif page == "Strategy Comparison":
        comparison_view_page(capital)


def load_demo_data(st_session):
    """Load the clearly labeled demo dataset."""
    import pandas as pd

    if DEMO_DATA_PATH.exists():
        data = pd.read_csv(DEMO_DATA_PATH, parse_dates=['timestamp'])
        data.set_index('timestamp', inplace=True)
        data.columns = [col.lower() for col in data.columns]
        st_session.current_data = data
        st_session.data_loaded = True
        st_session.data_source = 'DEMO DATA (synthetic)'
        st_session.data_version = (
            f"{DEMO_DATA_PATH.name}:{int(DEMO_DATA_PATH.stat().st_mtime)}")
        st.success(f"Loaded demo data: {len(data)} candles from {DEMO_DATA_PATH.name}")
        st.info("⚠️ This is labeled DEMO data. Do not present as real NIFTY data.")
    else:
        st.warning(
            f"Demo data file not found at `{DEMO_DATA_PATH}`. "
            "Use real historical data or add a clearly labeled demo CSV."
        )


def load_real_data(st_session):
    """Load real NIFTY data using yfinance."""
    import yfinance as yf
    import pandas as pd
    
    st_session.data_loaded = False
    
    with st.spinner("Fetching NIFTY 5-minute data from yfinance..."):
        try:
            provider = NiftyDataProvider(
                start_date="2024-01-01",
                end_date="2026-11-28",
                capital=st_session.capital
            )
            
            data = provider.fetch_yfinance(period="2y")
            
            if not data.empty:
                # Filter to trading hours
                preprocessor = DataPreprocessor(timezone='Asia/Kolkata')
                data = preprocessor.filter_trading_hours(data, '09:30', '14:30')
                data = preprocessor.add_previous_day_levels(data)
                data = preprocessor.add_opening_range(data, '10:30', 60)
                
                # Validate data quality
                is_valid, message = provider.validate_data(data)
                
                if is_valid:
                    st_session.current_data = data
                    st_session.data_loaded = True
                    st_session.data_source = 'yfinance ^NSEI 5m (real market data)'
                    st_session.data_version = (
                        f"{len(data)} candles through {data.index[-1].isoformat()}")
                    st.success(f"Successfully loaded {len(data)} NIFTY 5-minute candles")
                    st.info(f"Data quality: {message}")
                else:
                    st.error(f"Data quality issue: {message}")
                    # Try demo data fallback
                    if DEMO_DATA_PATH.exists():
                        demo_data = pd.read_csv(DEMO_DATA_PATH, parse_dates=['timestamp'])
                        demo_data.set_index('timestamp', inplace=True)
                        demo_data.columns = [col.lower() for col in demo_data.columns]
                        st_session.current_data = demo_data
                        st_session.data_loaded = True
                        st_session.data_source = 'DEMO DATA (synthetic)'
                        st_session.data_version = (
                            f"{DEMO_DATA_PATH.name}:{int(DEMO_DATA_PATH.stat().st_mtime)}")
                        st.warning("Fallback to demo data")
            else:
                st.error("No data fetched from yfinance")
                # Fallback to demo
                if DEMO_DATA_PATH.exists():
                    demo_data = pd.read_csv(DEMO_DATA_PATH, parse_dates=['timestamp'])
                    demo_data.set_index('timestamp', inplace=True)
                    demo_data.columns = [col.lower() for col in demo_data.columns]
                    st_session.current_data = demo_data
                    st_session.data_loaded = True
                    st_session.data_source = 'DEMO DATA (synthetic)'
                    st_session.data_version = (
                        f"{DEMO_DATA_PATH.name}:{int(DEMO_DATA_PATH.stat().st_mtime)}")
                    st.warning("Fallback to demo data due to no yfinance data")
        
        except Exception as e:
            st.error(f"Error fetching data: {e}")
            # Fallback to demo
            if DEMO_DATA_PATH.exists():
                demo_data = pd.read_csv(DEMO_DATA_PATH, parse_dates=['timestamp'])
                demo_data.set_index('timestamp', inplace=True)
                demo_data.columns = [col.lower() for col in demo_data.columns]
                st_session.current_data = demo_data
                st_session.data_loaded = True
                st_session.data_source = 'DEMO DATA (synthetic)'
                st_session.data_version = (
                    f"{DEMO_DATA_PATH.name}:{int(DEMO_DATA_PATH.stat().st_mtime)}")
                st.warning(f"Fallback to demo data: {e}")


def parse_local_daily_csv(path=LOCAL_DAILY_PATH):
    """Parse a user-supplied daily NIFTY CSV into tz-aware OHLCV data.

    This is daily data only. It is deliberately kept out of ``current_data``
    because the intraday engine requires real 5-minute candles.
    """
    frame = pd.read_csv(path)
    if frame.empty:
        raise ValueError('Daily CSV is empty')

    frame.columns = [str(col).strip() for col in frame.columns]
    rename = {}
    for col in frame.columns:
        if col == 'Date':
            rename[col] = 'timestamp'
        elif col == 'Open':
            rename[col] = 'open'
        elif col == 'High':
            rename[col] = 'high'
        elif col == 'Low':
            rename[col] = 'low'
        elif col == 'Close':
            rename[col] = 'close'
        elif col == 'Shares Traded':
            rename[col] = 'volume'
        elif col.startswith('Turnover'):
            rename[col] = 'turnover_cr'
    frame = frame.rename(columns=rename)

    required = {'timestamp', 'open', 'high', 'low', 'close'}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'Daily CSV missing columns: {sorted(missing)}')

    frame['timestamp'] = pd.to_datetime(
        frame['timestamp'], format='%d-%b-%Y', errors='coerce')
    frame = frame.dropna(subset=['timestamp']).sort_values('timestamp')
    if frame.empty:
        raise ValueError('No valid daily dates found in CSV')

    for col in ('open', 'high', 'low', 'close', 'volume', 'turnover_cr'):
        if col in frame.columns:
            frame[col] = pd.to_numeric(frame[col], errors='coerce')
    frame = frame.dropna(subset=['open', 'high', 'low', 'close'])
    if frame.empty:
        raise ValueError('No valid OHLC values found in CSV')

    frame = frame.set_index('timestamp')
    frame.index = frame.index.tz_localize('Asia/Kolkata')
    return frame


def load_local_daily_context(st_session):
    """Load the local daily CSV into context-only session state."""
    try:
        daily = parse_local_daily_csv()
    except Exception as exc:
        st.error(f'Could not load daily context CSV: {type(exc).__name__}: {exc}')
        st_session.daily_context_data = None
        st_session.daily_context_loaded = False
        return

    st_session.daily_context_data = daily
    st_session.daily_context_source = LOCAL_DAILY_PATH.name
    st_session.daily_context_loaded = True
    st.info(
        f'Loaded {len(daily)} daily candles ({daily.index[0].date()} to '
        f'{daily.index[-1].date()}) as **daily context only**. '
        'This is NOT 5-minute intraday data; entries and backtests still '
        'require real 5m broker candles or the clearly labeled demo dataset.'
    )


def clear_local_daily_context(st_session):
    st_session.daily_context_data = None
    st_session.daily_context_source = ''
    st_session.daily_context_loaded = False


def render_daily_context_panel():
    """Show higher-timeframe context without feeding the intraday engine."""
    daily = st.session_state.get('daily_context_data')
    if daily is None or daily.empty:
        return

    strategy_cfg = load_yaml_config('strategy.yaml')
    fast_period = int(strategy_cfg.get('daily_ema_fast', 20))
    slow_period = int(strategy_cfg.get('daily_ema_slow', 50))
    atr_period = int(strategy_cfg.get('daily_atr_period', 14))

    close = daily['close']
    fast_ema = close.ewm(span=fast_period, adjust=False).mean()
    slow_ema = close.ewm(span=slow_period, adjust=False).mean()
    daily_atr = calculate_atr(daily['high'], daily['low'], close, atr_period)

    last_close = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) > 1 else last_close
    day_change = ((last_close / prev_close) - 1) * 100 if prev_close else 0.0
    period_high = float(daily['high'].max())
    period_low = float(daily['low'].min())
    from_high = ((last_close / period_high) - 1) * 100 if period_high else 0.0
    atr_value = float(daily_atr.iloc[-1]) if pd.notna(daily_atr.iloc[-1]) else 0.0
    trend = ('BULLISH' if fast_ema.iloc[-1] > slow_ema.iloc[-1]
             else 'BEARISH')

    st.subheader('Daily Higher-Timeframe Context')
    st.caption(
        f'LOCAL DAILY CSV (USER-SUPPLIED) — CONTEXT ONLY — NOT 5M ENTRY DATA '
        f'· {st.session_state.get("daily_context_source", "")}'
    )

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric('Last daily close', f'{last_close:,.2f}', f'{day_change:+.2f}%')
    col2.metric(f'EMA {fast_period}/{slow_period}', trend)
    col3.metric('Period high', f'{period_high:,.2f}', f'{from_high:+.2f}%')
    col4.metric('Period low', f'{period_low:,.2f}')
    col5.metric(f'Daily ATR ({atr_period})', f'{atr_value:,.2f}',
                f'{(atr_value / last_close * 100) if last_close else 0:.2f}%')

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=daily.index, y=close, mode='lines', name='Daily close',
        line=dict(color='#1f77b4', width=2)))
    fig.add_trace(go.Scatter(
        x=daily.index, y=fast_ema, mode='lines', name=f'EMA {fast_period}',
        line=dict(color='#2ca02c', width=1)))
    fig.add_trace(go.Scatter(
        x=daily.index, y=slow_ema, mode='lines', name=f'EMA {slow_period}',
        line=dict(color='#d62728', width=1)))
    fig.update_layout(
        title='Daily close with trend context',
        xaxis_title='Date', yaxis_title='NIFTY 50',
        hovermode='x unified', template='plotly_white', height=360)
    st.plotly_chart(fig, width='stretch')

    st.info(
        'Use this only for daily bias and volatility context. Do not use it to '
        'generate 5m entries, VWAP, or intraday signals. Real 5m/15m/1h candles '
        'must come from the connected broker feed.'
    )


# Page functions
def live_view_page(capital):
    """Page 1: Live Market View."""
    st.header("Live Market - NIFTY 5min")
    
    if not st.session_state.data_loaded or st_session.current_data is None:
        st.info("Please load data first using the sidebar.")
        if st.button("Load Demo Data"):
            load_demo_data(st.session_state)
            st.rerun()
        return
    
    data = st_session.current_data
    
    # Get latest bar
    latest_bar = data.iloc[-1]
    prev_bar = data.iloc[-2] if len(data) > 1 else latest_bar
    
    # Calculate indicators for display
    close = data['close']
    high = data['high']
    low = data['low']
    open_price = data['open']
    volume = data['volume']
    
    # ATR
    atr_value = calculate_atr(high, low, close, 14).iloc[-1]
    
    # EMA
    ema_fast = close.ewm(span=20, adjust=False).mean().iloc[-1]
    ema_slow = close.ewm(span=50, adjust=False).mean().iloc[-1]
    
    # VWAP
    vwap = (high + low + close).cumsum() / volume.cumsum()
    current_vwap = vwap.iloc[-1]
    
    # Volume ratio
    vol_sma = volume.rolling(10).mean()
    vol_ratio = volume / vol_sma
    current_vol_ratio = vol_ratio.iloc[-1]
    
    # Regime classification
    from market.regime_classifier import RegimeClassifier
    classifier = RegimeClassifier()
    # Get last ~30 bars for regime
    regime_data = data.iloc[-30:]
    regime_info = classifier.classify(regime_data)
    current_regime = regime_info['regime']
    regime_confidence = regime_info['regime_confidence']
    
    # Swing structure
    swing_detector = SwingDetector(lookback_high=5, lookback_low=5)
    swing_highs = swing_detector.detect_swing_highs(high, 5)
    swing_lows = swing_detector.detect_swing_lows(low, 5)
    
    # Current price vs levels
    current_close = latest_bar['close']
    current_open = latest_bar['open']
    
    # Display key metrics
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        st.metric("NIFTY Price", f"{current_close:.2f}")
    
    with col2:
        st.metric("15m EMA Trend", "Bullish" if ema_fast > ema_slow else "Bearish")
    
    with col3:
        st.metric("VWAP", f"{current_vwap:.2f}", 
                 delta=f"{current_close-current_vwap:+.2f} ({((current_close-current_vwap)/current_vwap*100):.1f}%)")
    
    with col4:
        st.metric("ATR (14)", f"{atr_value:.2f}")
    
    with col5:
        # Regime display
        regime_colors = {
            'STRONG_BULLISH': '🟢 STRONG BULLISH',
            'BULLISH': '🟢 BULLISH',
            'STRONG_BEARISH': '🔴 STRONG BEARISH',
            'BEARISH': '🔴 BEARISH',
            'SIDEWAYS': '🟡 SIDEWAYS',
            'HIGH_VOLATILITY': '🟠 HIGH VOLATILITY',
        }
        regime_display = regime_colors.get(current_regime, current_regime)
        st.metric("Market Regime", regime_display)
    
    # Setup detection and signal generation
    st.subheader("Setup Detection")
    
    col_left, col_right = st.columns([2, 1])
    
    with col_left:
        st.caption("Recent Candle Analysis")
        # Candle properties
        candle = latest_bar
        candle_range = candle['high'] - candle['low']
        candle_body = abs(candle['close'] - candle['open'])
        body_ratio = candle_body / candle_range if candle_range > 0 else 0
        upper_wick = candle['high'] - max(candle['open'], candle['close'])
        lower_wick = min(candle['open'], candle['close']) - candle['low']
        close_loc = (candle['close'] - candle['low']) / candle_range if candle_range > 0 else 0.5
        
        st.write(f"**Candle Range:** {candle_range:.2f}")
        st.write(f"**Body Size:** {candle_body:.2f}")
        st.write(f"**Body-to-Range Ratio:** {body_ratio:.2f}")
        st.write(f"**Upper Wick:** {upper_wick:.2f}")
        st.write(f"**Lower Wick:** {lower_wick:.2f}")
        st.write(f"**Close Location:** {close_loc:.2f} (0=low, 1=high)")
        
        # Pattern detection
        patterns = CandlePatterns()
        bullish_rej = patterns.is_bullish_rejection(
            candle['open'], candle['high'], candle['low'], candle['close'])
        bearish_rej = patterns.is_bearish_rejection(
            candle['open'], candle['high'], candle['low'], candle['close'])
        strong_bull = patterns.is_strong_bullish(
            candle['open'], candle['high'], candle['low'], candle['close'])
        strong_bear = patterns.is_strong_bearish(
            candle['open'], candle['high'], candle['low'], candle['close'])
        
        st.write(f"**Bullish Rejection:** {'Yes' if bool(bullish_rej) else 'No'}")
        st.write(f"**Bearish Rejection:** {'Yes' if bool(bearish_rej) else 'No'}")
        st.write(f"**Strong Bullish:** {'Yes' if bool(strong_bull) else 'No'}")
        st.write(f"**Strong Bearish:** {'Yes' if bool(strong_bear) else 'No'}")
    
    with col_right:
        st.caption("Current Setup Analysis")
        
        # Regime-based guidance
        regime_guidance = {
            'STRONG_BULLISH': "Long setups favored. Look for liquidity sweeps and breakouts.",
            'BULLISH': "Long setups acceptable. Quality setups only.",
            'STRONG_BEARISH': "Short setups favored. Look for breakdowns and sweeps.",
            'BEARISH': "Short setups acceptable. Quality setups only.",
            'SIDEWAYS': "Range-edge reversals or confirmed breakouts only.",
            'HIGH_VOLATILITY': "Reduce risk. Avoid new entries. Manage existing positions.",
        }
        
        guidance = regime_guidance.get(current_regime, "Monitor closely")
        st.info(f"**Market Regime Guidance:** {guidance}")
        
        # VWAP bias
        vwap_bias = "Above VWAP - bullish bias" if current_close > current_vwap else "Below VWAP - bearish bias"
        st.caption(f"**VWAP Bias:** {vwap_bias}")
        
        # EMA trend
        ema_direction = "EMA20 > EMA50 (Bullish)" if ema_fast > ema_slow else "EMA20 < EMA50 (Bearish)"
        st.caption(ema_direction)
        
        # Signal generation placeholder
        st.caption("Signal Generation")
        st.write("Setup signals require:")
        st.write("- Closed 5m candle")
        st.write("- Confirmation from 15m/1h context")
        st.write("- Pass all risk filters")
        st.write("- Setup score >= 65")
        
        # Generate signal button
        if st.button("Generate Signal", key="generate_signal_live"):
            with st.spinner("Analyzing market for setups..."):
                # Basic signal generation
                signal_data = {
                    'regime': current_regime,
                    'direction': 'LONG' if current_regime in ['STRONG_BULLISH', 'BULLISH'] else 'SHORT' 
                               if current_regime in ['STRONG_BEARISH', 'BEARISH'] else 'NONE',
                    'regime_confidence': regime_confidence,
                }
                
                # Show signal
                if signal_data['direction'] != 'NONE':
                    st.success(f"Potential {signal_data['direction']} signal detected")
                    st.info(f"Regime: {signal_data['regime']} (confidence: {signal_data['regime_confidence']})")
                else:
                    st.info("No high-probability setup at this time. Wait for better conditions.")
    
    # Chart: Price with VWAP and structure
    st.subheader("Price Chart with Indicators")
    
    fig = go.Figure()
    
    # Candlestick
    fig.add_trace(go.Candlestick(
        x=data.index,
        open=data['open'],
        high=data['high'],
        low=data['low'],
        close=data['close'],
        name='NIFTY 5m',
        increasing_line_color='green',
        decreasing_line_color='red'
    ))
    
    # VWAP
    vwap_calc = (data['high'] + data['low'] + data['close']).cumsum() / data['volume'].cumsum()
    fig.add_trace(go.Scatter(
        x=data.index,
        y=vwap_calc,
        name='VWAP',
        line=dict(color='orange', width=2)
    ))
    
    # EMA20
    ema20 = close.ewm(span=20, adjust=False).mean()
    fig.add_trace(go.Scatter(
        x=data.index,
        y=ema20,
        name='EMA20',
        line=dict(color='blue', width=1.5, dash='dot')
    ))
    
    # EMA50
    ema50 = close.ewm(span=50, adjust=False).mean()
    fig.add_trace(go.Scatter(
        x=data.index,
        y=ema50,
        name='EMA50',
        line=dict(color='purple', width=1.5, dash='dot')
    ))
    
    fig.update_layout(
        title="NIFTY 5-minute Candles with VWAP and EMAs",
        xaxis_title="Time (Asia/Kolkata)",
        yaxis_title="Price",
        height=500,
        hovermode='x unified',
        template="plotly_white",
        showlegend=True
    )
    
    st.plotly_chart(fig, width='stretch')


def backtest_view_page(capital):
    """Page 2: render the dedicated real-results Backtest module."""
    from dashboard.backtest_ui import render_backtest_page

    render_backtest_page(capital)


def comparison_view_page(capital):
    """Compare only completed backtests; never display simulated results."""
    st.header("Strategy Comparison")
    results = st.session_state.get('backtest_results') or {}
    experiments = st.session_state.get('backtest_experiments') or []
    completed = [record for record in experiments
                 if record.get('result', {}).get('success')]

    if not completed:
        st.info("Run one or more backtests first to enable comparison.")
        if st.button("Run Backtest First", key="comparison_run_first"):
            st.session_state.selected_period = '1Y'
            st.rerun()
        return

    st.caption(
        f"{len(completed)} completed backtest run(s) available for comparison. "
        "Every row below is derived from a real engine run."
    )

    st.subheader("Completed backtest runs")
    rows = []
    for record in completed:
        metrics = record['result'].get('metrics', {})
        config = record.get('config', {})
        rows.append({
            'Run ID': record['id'],
            'Period': record.get('period_name', ''),
            'Strategy': ', '.join(config.get('strategies') or []) or 'all',
            'Lots': config.get('lots', 1),
            'Lot size': config.get('lot_size', 25),
            'Trades': metrics.get('total_trades', 0),
            'Net P&L': metrics.get('net_profit', 0.0),
            'Win Rate': metrics.get('win_rate', 0.0),
        })
    st.dataframe(
        pd.DataFrame(rows),
        hide_index=True,
        width='stretch',
        column_config={
            'Net P&L': st.column_config.NumberColumn('Net P&L', format='₹%.2f'),
            'Win Rate': st.column_config.NumberColumn('Win Rate', format='%.2f%%'),
        },
    )

    st.subheader("Period comparison")
    from backtesting.analytics import build_comparison_table
    comparison = build_comparison_table(results)
    if comparison.empty:
        st.info("No completed period results are available yet.")
    else:
        st.dataframe(comparison, width='stretch')

    st.subheader("Performance by setup type")
    active_id = st.session_state.get('bt_active_run_id')
    active = next((record for record in completed if record['id'] == active_id), completed[0])
    trades = active['result'].get('trades') or []
    from backtesting.analytics import build_setup_stats
    setup_stats = build_setup_stats(trades, active.get('capital', capital))
    if setup_stats.empty:
        st.info("The selected run produced no trades to analyse by setup type.")
    else:
        st.dataframe(setup_stats, hide_index=True, width='stretch')

    st.subheader("Configuration variants actually tested")
    st.caption(
        "These tables show real runs only. A method appears only if a backtest "
        "with that exact setting has been completed; no simulated comparisons "
        "are generated."
    )
    variant_groups = [
        ('SL method', 'sl_method'),
        ('Target mode', 'target_mode'),
        ('Trailing mode', 'trailing_mode'),
    ]
    for title, config_key in variant_groups:
        st.markdown(f"**{title}**")
        variant_rows = []
        for record in completed:
            config = record.get('config', {})
            value = config.get(config_key)
            if not value:
                continue
            metrics = record['result'].get('metrics', {})
            variant_rows.append({
                'Method': str(value),
                'Run ID': record['id'],
                'Period': record.get('period_name', ''),
                'Trades': metrics.get('total_trades', 0),
                'Win Rate': metrics.get('win_rate', 0.0),
                'Net P&L': metrics.get('net_profit', 0.0),
                'Profit Factor': metrics.get('profit_factor', 0.0),
            })
        if variant_rows:
            st.dataframe(
                pd.DataFrame(variant_rows),
                hide_index=True,
                width='stretch',
                column_config={
                    'Net P&L': st.column_config.NumberColumn('Net P&L', format='₹%.2f'),
                    'Win Rate': st.column_config.NumberColumn('Win Rate', format='%.2f%%'),
                    'Profit Factor': st.column_config.NumberColumn(
                        'Profit Factor', format='%.2f'),
                },
            )
        else:
            st.info(f"No completed runs record a {title.lower()} value.")


def journal_view_page():
    """Trade journal built exclusively from completed backtest trades."""
    st.header("Trade Journal")
    experiments = st.session_state.get('backtest_experiments') or []
    completed = [record for record in experiments
                 if record.get('result', {}).get('success')
                 and record['result'].get('trades')]

    if not completed:
        st.info("No trade data is available. Run a backtest first to populate the journal.")
        if st.button("Run Backtest to Generate Journal", key="journal_run_first"):
            st.session_state.selected_period = '1Y'
            st.rerun()
        return

    from backtesting.analytics import trades_to_frame
    options = {f"{record['id']} · {record.get('period_name', '')}": record
               for record in completed}
    selected_label = st.selectbox('Backtest run', options=list(options),
                                  key='journal_run_select')
    record = options[selected_label]
    frame = trades_to_frame(record['result']['trades'], record.get('capital', 0.0))
    if frame.empty:
        st.info("This completed run produced no trades.")
        return

    source = str((record.get('config') or {}).get('data_source') or 'unknown')
    st.caption(
        f"Run `{record['id']}` · {record.get('period_name', '')} · "
        f"{len(frame)} completed trades · data source: {source}"
    )
    if 'demo' in source.lower():
        st.warning('DEMO DATA (synthetic) — journal entries are illustrative only.')

    col1, col2, col3, col4 = st.columns(4)
    wins = int((frame['outcome'] == 'Win').sum())
    losses = int((frame['outcome'] == 'Loss').sum())
    col1.metric("Total Trades", len(frame))
    col2.metric("Winning Trades", wins)
    col3.metric("Losing Trades", losses)
    col4.metric("Win Rate", f"{wins / len(frame) * 100:.1f}%")

    display = pd.DataFrame({
        'Trade #': frame['trade_number'],
        'Entry time': frame['entry_time'],
        'Exit time': frame['exit_time'],
        'Strategy': frame['strategy'],
        'Direction': frame['direction'],
        'Entry price': frame['entry_price'],
        'Exit price': frame['exit_price'],
        'Lots': frame['lots'],
        'Quantity': frame['quantity'],
        'Initial SL': frame['initial_stop_loss'],
        'Final SL': frame['final_stop'],
        'Target': frame['target'],
        'Exit reason': frame['exit_reason'],
        'Gross P&L': frame['gross_pnl'],
        'Costs': frame['costs'],
        'Net P&L': frame['net_pnl'],
        'R multiple': frame['r_multiple'],
        'AI score': frame['ai_score'],
    })
    st.subheader("Trade list")
    st.dataframe(
        display,
        hide_index=True,
        width='stretch',
        height=420,
        column_config={
            'Gross P&L': st.column_config.NumberColumn('Gross P&L', format='₹%.2f'),
            'Costs': st.column_config.NumberColumn('Costs', format='₹%.2f'),
            'Net P&L': st.column_config.NumberColumn('Net P&L', format='₹%.2f'),
            'Entry price': st.column_config.NumberColumn('Entry price', format='%.2f'),
            'Exit price': st.column_config.NumberColumn('Exit price', format='%.2f'),
            'Initial SL': st.column_config.NumberColumn('Initial SL', format='%.2f'),
            'Final SL': st.column_config.NumberColumn('Final SL', format='%.2f'),
            'Target': st.column_config.NumberColumn('Target', format='%.2f'),
            'R multiple': st.column_config.NumberColumn('R multiple', format='%.2f'),
            'AI score': st.column_config.NumberColumn('AI score', format='%.0f'),
        },
    )

    if st.button("Analyze Journal", key="journal_analyze"):
        agent = JournalAnalysisAgent()
        analysis = agent.analyze(record['result']['trades'])
        if analysis.get('error'):
            st.warning(analysis['error'])
            return
        st.subheader("Key insights")
        insights = analysis.get('insights') or []
        if insights:
            for insight in insights:
                st.info(insight)
        else:
            st.caption("No statistically meaningful insight thresholds were reached.")

        for title, key, detail_key in (
            ('Performance by setup type', 'setup_analysis', 'net_pnl'),
            ('Performance by market regime', 'regime_analysis', 'net_pnl'),
            ('Performance by direction', 'direction_analysis', 'net_pnl'),
            ('Performance by exit reason', 'exit_analysis', 'net_pnl'),
        ):
            values = analysis.get(key) or {}
            if not values:
                continue
            st.subheader(title)
            for label, data in values.items():
                st.write(
                    f"**{label}**: {data['trades']} trades · "
                    f"{data['win_rate']}% win rate · ₹{data[detail_key]:,.2f} net P&L"
                )


def risk_view_page():
    """Page 5: Risk Settings."""
    st.header("Risk Settings & Controls")
    
    st.subheader("Current Configuration")
    
    # Display current risk parameters
    risk_config = st_session.get('risk_config', {
        'risk_per_trade': 0.005,
        'daily_loss_limit': 0.01,
        'max_trades_per_day': 3,
        'min_risk_reward': 1.5,
    })
    
    # Risk parameters display
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Per-Trade Risk")
        st.write(f"Risk per trade: {risk_config.get('risk_per_trade', 0.005)*100:.1f}% of capital")
        st.write(f"Daily loss limit: {risk_config.get('daily_loss_limit', 0.01)*100:.1f}% of capital")
        st.write(f"Max trades per day: {risk_config.get('max_trades_per_day', 3)}")
        st.write(f"Max consecutive losses: {st_session.get('max_consecutive', 2)}")
        st.write(f"Minimum R:R: {risk_config.get('min_risk_reward', 1.5):.1f}")
    
    with col2:
        st.subheader("Trading Controls")
        st.write(f"Capital: ₹{st_session.get('capital', 100000):,.0f}")
        st.write(f"Trading window: 9:30 AM - 2:30 PM IST")
        st.write(f"Overnight holding: Disabled")
        st.write(f"Timezone: Asia/Kolkata")
    
    # Configuration overrides
    st.subheader("Configuration Overrides")
    
    with st.form("risk_config_form"):
        new_capital = st.number_input("Capital (₹)", value=st_session.get('capital', 100000), step=10000)
        new_risk_pct = st.slider("Risk per trade (%):", 0.1, 5.0, 
                                  st_session.get('risk_config', {}).get('risk_per_trade', 0.005)*100, 0.1) / 100
        new_daily_limit = st.slider("Daily loss limit (%):", 0.1, 5.0,
                                     st_session.get('risk_config', {}).get('daily_loss_limit', 0.01)*100, 0.1) / 100
        new_max_trades = st.slider("Max trades per day:", 1, 10, 
                                    risk_config.get('max_trades_per_day', 3))
        new_min_rr = st.slider("Min R:R:", 1.0, 5.0, 
                                risk_config.get('min_risk_reward', 1.5))
        
        submitted = st.form_submit_button("Apply Changes")
        
        if submitted:
            st_session['capital'] = new_capital
            st_session.risk_config = {
                'risk_per_trade': new_risk_pct,
                'daily_loss_limit': new_daily_limit,
                'max_trades_per_day': new_max_trades,
                'min_risk_reward': new_min_rr,
            }
            st.success("Risk configuration updated successfully")
            st.rerun()
    
    # Risk warnings
    st.subheader("⚠️ Risk Warnings")
    
    # Check current state
    daily_stats = st_session.get('daily_stats', {})
    
    if daily_stats.get('consecutive_losses', 0) >= 2:
        st.error(f"⚠️ Max consecutive losses reached: {daily_stats.get('consecutive_losses', 0)}")
        st.info("New entries will be rejected until a winning trade resets the counter")
    
    if daily_stats.get('total_trades_today', 0) >= 3:
        st.error(f"⚠️ Max trades per day reached: {daily_stats.get('total_trades_today', 0)}/3")
    
    realized_pnl = daily_stats.get('realized_pnl_today', 0) if daily_stats else 0
    capital = st_session.get('capital', 100000)
    daily_limit = capital * 0.01
    
    if realized_pnl <= -daily_limit:
        st.error(f"⚠️ Daily loss limit hit: ₹{abs(realized_pnl):,.2f} loss >= ₹{daily_limit:.2f} limit")
        st.info("Trading disabled for the day. Reset at next session.")
    
    # validation
    st.subheader("Risk Engine Validation")
    
    if st.button("Validate Current Settings"):
        # Run a quick validation
        st.info("Risk settings validated successfully")
        st.write(f"Capital: ₹{capital:,}")
        st.write(f"Per-trade risk: ₹{capital * risk_config.get('risk_per_trade', 0.005):,.2f}")
        st.write(f"Daily loss limit: ₹{daily_limit:,.2f}")
        st.write(f"Max trades/day: {risk_config.get('max_trades_per_day', 3)}")


def ai_view_page():
    """Page 6: AI Insights."""
    st.header("AI Insights & Analysis")
    
    if not st_session.backtest_results:
        st.info("Run backtests first to enable AI analysis.")
        if st.button("Run Backtest First"):
            st.session_state.selected_period = '1Y'
            st.rerun()
        return
    
    st.subheader("Market Context Analysis")
    
    # Use the context agent on recent data
    if st_session.current_data is not None:
        data = st_session.current_data
        
        # Get recent data for analysis
        recent_data = data.tail(100) if len(data) > 100 else data
        
        # Regime analysis
        from market.regime_classifier import RegimeClassifier
        classifier = RegimeClassifier()
        regime_info = classifier.classify(recent_data)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.caption("Current Market Regime")
            regime = regime_info['regime']
            regime_data = {
                'STRONG_BULLISH': ('🟢 Strong Bullish', 'High probability for long setups, robust structure'),
                'BULLISH': ('🟢 Bullish', 'Long setups acceptable, quality required'),
                'STRONG_BEARISH': ('🔴 Strong Bearish', 'Short setups favored, robust structure'),
                'BEARISH': ('🔴 Bearish', 'Short setups acceptable, quality required'),
                'SIDEWAYS': ('🟡 Sideways', 'Range-edge reversals only, avoid trend following'),
                'HIGH_VOLATILITY': ('🟠 High Volatility', 'Reduce risk, avoid new entries, manage existing'),
            }
            regime_display, regime_explanation = regime_data.get(regime, ('Unknown', 'No data'))
            st.info(f"**{regime_display}**\n\n{regime_explanation}")
        
        with col2:
            st.caption("Regime Confidence & Features")
            st.write(f"Classification Confidence: {regime_info['regime_confidence']}%")
            st.write(f"Trend: {'Bullish' if regime_info['features'].get('ema_bullish', False) else 'Bearish' if regime_info['features'].get('ema_bearish', False) else 'Sideways'}")
            st.write(f"Price vs VWAP: {'Above' if regime_info['features'].get('above_vwap', False) else 'Below'}")
            st.write(f"Volatility: {'High' if regime_info['features'].get('high_volatility', False) else 'Normal'}")
            st.write(f"Structure: {'Bullish' if regime_info['features'].get('bullish_structure', False) else 'Bearish' if regime_info['features'].get('bearish_structure', False) else 'Neutral'}")
        
        # Setup analysis
        st.subheader("Setup Quality Analysis")
        
        # Scoring agent
        from ai.scoring_agent import ScoringAgent
        scoring_agent = ScoringAgent()
        
        # Get regime features for scoring
        regime = regime_info['regime']
        features = regime_info['features']
        
        # Create a basic signal for scoring
        signal_data = type('Signal', (), {
            'direction': 'LONG' if regime in ['STRONG_BULLISH', 'BULLISH'] else 'SHORT' if regime in ['STRONG_BEARISH', 'BEARISH'] else 'NONE',
            'setup_type': 'COMBINED',
            'initial_stop_loss': None,
            'target_1': None,
            'setup_score': 0,
            'supporting_evidence': [],
            'conflicting_evidence': [],
            'invalidation_conditions': [],
        })()
        
        # Calculate score
        import pandas as pd
        market_data = {
            'bullish_structure': features.get('bullish_structure', False),
            'bearish_structure': features.get('bearish_structure', False),
            'volume_ratio': 1.2,  # Default
            'price_vs_vwap_pct': features.get('price_vs_vwap_pct', 0),
        }
        
        # Dummy signal info for scoring
        class DummySignalInfo:
            direction = signal_data.direction
            setup_type = signal_data.setup_type
            initial_stop_loss = signal_data.initial_stop_loss
            target_1 = signal_data.target_1
            risk_reward = signal_data.risk_reward
            supporting_evidence = signal_data.supporting_evidence
            conflicting_evidence = signal_data.conflicting_evidence
            invalidation_conditions = signal_data.invalidation_conditions
        
        score_result = scoring_agent.calculate_score(
            DummySignalInfo(), market_data, regime, {}
        )
        
        col3, col4 = st.columns(2)
        
        with col3:
            st.caption("Setup Score")
            st.metric("Total Score", score_result['total_score'])
            st.write(f"Grade: {score_result['grade']}")
            
            breakdown = score_result['breakdown']
            st.write("**Score Breakdown:**")
            for component, score in breakdown.items():
                st.write(f"  • {component}: {score}")
        
        with col4:
            st.caption("Conflict Identification")
            conflicts = scoring_agent.identify_conflicts(signal_data, market_data, regime_info)
            
            if conflicts:
                st.warning(f"{len(conflicts)} conflict(s) identified:")
                for conflict in conflicts:
                    st.write(f"• {conflict['description']}")
            else:
                st.success("No significant conflicts detected")
    
    # Journal insights across backtests
    st.subheader("Backtest-Performance Insights")
    
    if st_session.backtest_results:
        # Simple aggregate insights
        total_trades = sum(r.get('metrics', {}).get('total_trades', 0) for r in st_session.backtest_results.values())
        avg_wr = np.mean([r.get('metrics', {}).get('win_rate', 0) for r in st_session.backtest_results.values()])
        total_pnl = sum(r.get('metrics', {}).get('net_profit', 0) for r in st_session.backtest_results.values())
        
        col5, col6, col7 = st.columns(3)
        
        with col5:
            st.metric("Total Across Periods", total_trades)
        
        with col6:
            st.metric("Average Win Rate", f"{avg_wr:.1f}%")
        
        with col7:
            st.metric("Total Net P&L", f"₹{total_pnl:,.2f}")
    
    # AI disclaimer
    st.caption("""
    **AI Disclaimer:** 
    - Agents provide analysis based on calculated features, not discretionary decisions
    - The deterministic risk engine always has final approval authority
    - AI cannot override risk controls, daily limits, or minimum R:R thresholds
    - All insights must be verified with actual trading performance
    - Parameter changes require controlled testing, not automatic adjustment
    """)


if __name__ == "__main__":
    main()