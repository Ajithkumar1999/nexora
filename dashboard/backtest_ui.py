"""Dedicated Backtest page.

All KPIs, charts, comparison rows and trade rows below are derived from
completed ``BacktestEngine`` results stored in session state. This module
never generates sample, simulated or projected performance data.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from backtesting.analytics import (
    TRADE_COLUMNS,
    build_comparison_table,
    build_direction_stats,
    build_drawdown_curve,
    build_equity_curve,
    build_monthly_pnl,
    build_r_analysis,
    build_setup_stats,
    build_time_of_day_stats,
    build_win_loss_summary,
    trades_to_frame,
)
from backtesting.engine import BacktestEngine
from backtesting.period_comparison import PeriodComparisonEngine
from backtesting.periods import (
    LABELS,
    PERIOD_OPTIONS,
    PRESET_PERIODS,
    normalize_period,
    resolve_period_bounds,
    slice_period,
    validate_period_data,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

STRATEGY_LABELS = {
    'LIQUIDITY_SWEEP': 'Liquidity Sweep',
    'BREAKOUT_RETEST': 'Breakout Retest',
    'TREND_PULLBACK': 'Trend Pullback',
}
STRATEGY_CODES = {value: key for key, value in STRATEGY_LABELS.items()}
DIRECTION_FILTERS = {
    'Long only': 'LONG_ONLY',
    'Short only': 'SHORT_ONLY',
    'Both': 'BOTH',
}

POSITIVE_COLOR = '#26a69a'
NEGATIVE_COLOR = '#ef5350'
NEUTRAL_COLOR = '#90a4ae'
ACCENT_COLOR = '#4c9aff'


@st.cache_data(show_spinner=False)
def _load_yaml(name: str) -> Dict[str, Any]:
    path = PROJECT_ROOT / 'config' / name
    try:
        import yaml
        with path.open('r', encoding='utf-8') as handle:
            return yaml.safe_load(handle) or {}
    except Exception:
        return {}


def _defaults() -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    return (
        _load_yaml('backtest.yaml'),
        _load_yaml('risk.yaml'),
        _load_yaml('strategy.yaml'),
    )


def _money(value: Any) -> str:
    try:
        return f"₹{float(value):,.2f}"
    except (TypeError, ValueError):
        return '—'


def _percent(value: Any, decimals: int = 2) -> str:
    try:
        return f"{float(value):.{decimals}f}%"
    except (TypeError, ValueError):
        return '—'


def _number(value: Any, decimals: int = 2) -> str:
    try:
        number = float(value)
        if number == float('inf'):
            return '∞'
        return f"{number:,.{decimals}f}"
    except (TypeError, ValueError):
        return '—'


DIRECTION_LABELS = {code: label for label, code in DIRECTION_FILTERS.items()}


def _saved_run_to_controls(record: Dict[str, Any]) -> Dict[str, Any]:
    """Translate a saved run snapshot back into Backtest widget state."""
    config = record.get('config') or {}
    result = record.get('result') or {}
    period = normalize_period(
        result.get('period') or record.get('period') or '1Y')
    controls: Dict[str, Any] = {
        'bt_period': LABELS[period],
        'bt_capital': float(record.get('capital') or 100000.0),
        'bt_lots': int(config.get('lots', 1)),
        'bt_lot_size': int(config.get('lot_size', 25)),
        'bt_strategies': [
            STRATEGY_LABELS.get(str(code), str(code))
            for code in (config.get('strategies') or [])
        ],
        'bt_direction': DIRECTION_LABELS.get(
            str(config.get('direction_filter', 'BOTH')), 'Both'),
        'bt_sl_method': str(config.get('sl_method', 'ATR')),
        'bt_sl_atr_mult': float(config.get('sl_atr_multiplier', 1.2)),
        'bt_target_mode': str(config.get('target_mode', 'Hybrid')),
        'bt_target_pct': float(config.get('target_1r_pct', 50)),
        'bt_trailing': bool(config.get('enable_trailing', True)),
        'bt_trailing_mode': str(config.get('trailing_mode', 'ATR')),
        'bt_trailing_atr_mult': float(config.get('trailing_atr_multiplier', 1.5)),
        'bt_breakeven_at': float(config.get('breakeven_activate_at', 1.0)),
        'bt_min_rr': float(config.get('min_risk_reward', 1.5)),
        'bt_min_ai_score': float(config.get('min_setup_score', 65)),
        'bt_entry_validity': int(config.get('entry_order_validity_bars', 3)),
        'bt_slippage_pct': float(config.get('slippage_pct', 0.001)) * 100.0,
        'bt_brokerage': float(config.get('brokerage', 10.0)),
        'bt_exchange_fee': float(config.get('exchange_fee', 5.0)),
        'bt_gst': float(config.get('gst', 18.0)),
        'bt_stt': float(config.get('stt', 0.1)),
    }
    for source, target in (('actual_start', 'bt_custom_start'),
                           ('actual_end', 'bt_custom_end')):
        value = result.get(source)
        if value:
            try:
                controls[target] = pd.Timestamp(value).date()
            except (TypeError, ValueError):
                pass
    return controls


def _seed_controls(data: pd.DataFrame, backtest_cfg: Dict[str, Any],
                   risk_cfg: Dict[str, Any], strategy_cfg: Dict[str, Any]) -> None:
    """Seed widget state before widgets are created, including load-settings."""
    index = data.index
    first_day = index.min().date() if len(index) else pd.Timestamp.today().date()
    last_day = index.max().date() if len(index) else pd.Timestamp.today().date()

    defaults = {
        'bt_period': str(backtest_cfg.get('default_period', '1 Year')),
        'bt_custom_start': first_day,
        'bt_custom_end': last_day,
        'bt_strategies': [
            STRATEGY_LABELS.get(str(code), str(code))
            for code in (backtest_cfg.get('strategies') or STRATEGY_CODES.values())
        ],
        'bt_direction': str(backtest_cfg.get('default_direction', 'Both')),
        'bt_lots': int(backtest_cfg.get('default_lots', 1)),
        'bt_lot_size': int(
            backtest_cfg.get('default_lot_size') or risk_cfg.get('lot_size', 25)),
        'bt_capital': float(
            st.session_state.get('capital') or backtest_cfg.get('default_capital', 100000.0)),
        'bt_sl_method': str(strategy_cfg.get('sl_method', 'ATR')),
        'bt_sl_atr_mult': float(
            strategy_cfg.get('atr_multiplier', 1.2)),
        'bt_target_mode': str(strategy_cfg.get('target_mode', 'Hybrid')),
        'bt_target_pct': float(strategy_cfg.get('target_1r_percent', 50)),
        'bt_trailing': bool(strategy_cfg.get('enable_trailing', True)),
        'bt_trailing_mode': str(strategy_cfg.get('trailing_mode', 'ATR')),
        'bt_trailing_atr_mult': float(strategy_cfg.get('atr_trailing_multiplier', 1.5)),
        'bt_breakeven_at': float(strategy_cfg.get('breakeven_activate_at', 1.0)),
        'bt_min_rr': float(strategy_cfg.get('min_risk_reward', 1.5)),
        'bt_min_ai_score': float(backtest_cfg.get('default_min_ai_score', 65)),
        'bt_entry_validity': int(backtest_cfg.get('entry_order_validity_bars', 3)),
        'bt_slippage_pct': float(backtest_cfg.get('slippage_pct', 0.1)),
        'bt_brokerage': float(
            backtest_cfg.get('brokerage', risk_cfg.get('brokerage_per_order', 10.0))),
        'bt_exchange_fee': float(
            backtest_cfg.get('exchange_fee', risk_cfg.get('exchange_fee_per_order', 5.0))),
        'bt_gst': float(backtest_cfg.get('gst', risk_cfg.get('gst_percentage', 0.18) * 100)),
        'bt_stt': float(backtest_cfg.get('stt', risk_cfg.get('stt_percentage', 0.001) * 100)),
    }

    pending = st.session_state.pop('bt_pending_config', None)
    if isinstance(pending, dict):
        for key, value in pending.items():
            if key in defaults:
                st.session_state[key] = value
        return

    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def _data_summary(data: pd.DataFrame) -> str:
    if data is None or data.empty:
        return 'No candles loaded'
    index = data.index
    days = int(index.normalize().nunique())
    return (
        f"{len(data):,} candles · {days} trading days · "
        f"{index.min().date()} to {index.max().date()}"
    )


def _build_config(form_values: Dict[str, Any], risk_cfg: Dict[str, Any],
                  strategy_cfg: Dict[str, Any], capital: float) -> Dict[str, Any]:
    strategies = [
        STRATEGY_CODES.get(str(item), str(item))
        for item in (form_values.get('strategies') or [])
    ]
    return {
        'lots': int(form_values['lots']),
        'lot_size': int(form_values['lot_size']),
        'position_sizing': 'fixed_lots',
        'strategies': strategies,
        'direction_filter': DIRECTION_FILTERS.get(
            str(form_values.get('direction', 'Both')), 'BOTH'),
        'min_setup_score': float(form_values['min_ai_score']),
        'min_risk_reward': float(form_values['min_rr']),
        'sl_method': str(form_values['sl_method']),
        'sl_atr_multiplier': float(form_values['sl_atr_mult']),
        'target_mode': str(form_values['target_mode']),
        'target_1r_pct': float(form_values['target_pct']),
        'enable_trailing': bool(form_values['trailing']),
        'trailing_mode': str(form_values['trailing_mode']),
        'trailing_atr_multiplier': float(form_values['trailing_atr_mult']),
        'breakeven_activate_at': float(form_values['breakeven_at']),
        'entry_order_validity_bars': int(form_values['entry_validity']),
        'slippage_pct': float(form_values['slippage_pct']) / 100.0,
        'brokerage': float(form_values['brokerage']),
        'exchange_fee': float(form_values['exchange_fee']),
        'gst': float(form_values['gst']),
        'stt': float(form_values['stt']),
        'trading_start': str(strategy_cfg.get('trading_start', '09:30')),
        'trading_end': str(strategy_cfg.get('trading_end', '14:30')),
        'capital': float(capital),
        'risk_per_trade': float(
            risk_cfg.get('risk_per_trade', 0.005)),
        'data_source': str(st.session_state.get('data_source') or 'unknown'),
        'data_version': str(st.session_state.get('data_version') or ''),
    }


def _form_values() -> Dict[str, Any]:
    keys = {
        'period': 'bt_period',
        'custom_start': 'bt_custom_start',
        'custom_end': 'bt_custom_end',
        'strategies': 'bt_strategies',
        'direction': 'bt_direction',
        'lots': 'bt_lots',
        'lot_size': 'bt_lot_size',
        'capital': 'bt_capital',
        'sl_method': 'bt_sl_method',
        'sl_atr_mult': 'bt_sl_atr_mult',
        'target_mode': 'bt_target_mode',
        'target_pct': 'bt_target_pct',
        'trailing': 'bt_trailing',
        'trailing_mode': 'bt_trailing_mode',
        'trailing_atr_mult': 'bt_trailing_atr_mult',
        'breakeven_at': 'bt_breakeven_at',
        'min_rr': 'bt_min_rr',
        'min_ai_score': 'bt_min_ai_score',
        'entry_validity': 'bt_entry_validity',
        'slippage_pct': 'bt_slippage_pct',
        'brokerage': 'bt_brokerage',
        'exchange_fee': 'bt_exchange_fee',
        'gst': 'bt_gst',
        'stt': 'bt_stt',
    }
    return {name: st.session_state.get(key) for name, key in keys.items()}


def _run_engine(data_slice: pd.DataFrame, capital: float, config: Dict[str, Any],
                risk_cfg: Dict[str, Any], fill_model: str) -> Dict[str, Any]:
    engine = BacktestEngine(
        data=data_slice,
        config=config,
        risk_config=risk_cfg,
        capital=capital,
        fill_model_mode=fill_model,
    )
    return engine.run_backtest()


def _store_result(result: Dict[str, Any], period_key: str, period_label: str,
                  config: Dict[str, Any], risk_cfg: Dict[str, Any],
                  capital: float) -> Dict[str, Any]:
    record = {
        'id': str(result.get('run_id') or f"run_{pd.Timestamp.now().value}"),
        'run_timestamp': result.get('run_timestamp') or pd.Timestamp.now(
            tz='Asia/Kolkata').isoformat(),
        'period': result.get('period') or period_key,
        'period_name': result.get('period_name') or period_label,
        'capital': float(capital),
        'config': dict(config),
        'risk_config': dict(risk_cfg),
        'result': result,
    }
    experiments = st.session_state.setdefault('backtest_experiments', [])
    experiments.insert(0, record)
    if result.get('success'):
        st.session_state.backtest_results[period_key] = result
    st.session_state['bt_active_run_id'] = record['id']
    st.session_state['bt_last_run'] = {
        'timestamp': record['run_timestamp'],
        'status': 'complete' if result.get('success') else 'failed',
        'message': (f"{period_label}: {result.get('trade_count', 0)} trades" if result.get('success')
                    else str(result.get('error', 'Backtest failed'))),
        'run_id': record['id'],
    }
    return record


def _selected_bounds(data: pd.DataFrame, values: Dict[str, Any]) -> Dict[str, Any]:
    period = normalize_period(values['period'])
    return resolve_period_bounds(
        data.index,
        period,
        custom_start=values.get('custom_start'),
        custom_end=values.get('custom_end'),
    )


def _run_single(data: pd.DataFrame, values: Dict[str, Any], config: Dict[str, Any],
                risk_cfg: Dict[str, Any], fill_model: str) -> None:
    period = normalize_period(values['period'])
    period_label = LABELS[period]
    with st.status(f"Running {period_label} backtest…", expanded=True) as status:
        st.write('Validating selected date range and 5-minute candles')
        try:
            period_data, bounds = slice_period(
                data, period,
                custom_start=values.get('custom_start'),
                custom_end=values.get('custom_end'))
        except ValueError as exc:
            status.update(label='Backtest could not start', state='error')
            st.error(str(exc))
            st.session_state['bt_last_run'] = {
                'timestamp': pd.Timestamp.now(tz='Asia/Kolkata').isoformat(),
                'status': 'failed',
                'message': str(exc),
            }
            return

        valid, message = validate_period_data(
            period_data,
            min_candles=int(_load_yaml('backtest.yaml').get('min_candles', 60)),
            min_trading_days=int(_load_yaml('backtest.yaml').get('min_trading_days', 1)),
        )
        st.write(f"{message} ({bounds['candles']:,} candles, "
                 f"{bounds['trading_days']} trading days)")
        if not valid:
            status.update(label='Insufficient data', state='error')
            st.error(message)
            st.session_state['bt_last_run'] = {
                'timestamp': pd.Timestamp.now(tz='Asia/Kolkata').isoformat(),
                'status': 'failed',
                'message': message,
            }
            return

        st.write('Running chronological simulation with completed candles only')
        result = _run_engine(
            period_data, float(values['capital']), config, risk_cfg, fill_model)
        if result.get('success'):
            result.update({
                'period': period,
                'period_name': period_label,
                'actual_start': (
                    bounds['actual_start'].isoformat() if bounds['actual_start'] else None),
                'actual_end': (
                    bounds['actual_end'].isoformat() if bounds['actual_end'] else None),
                'requested_start': bounds['requested_start'].isoformat(),
                'requested_end': bounds['requested_end'].isoformat(),
                'num_trading_days': bounds['trading_days'],
                'data_points': bounds['candles'],
            })
            record = _store_result(
                result, period, period_label, config, risk_cfg, float(values['capital']))
            status.update(
                label=f"Completed {period_label}: {result.get('trade_count', 0)} trades",
                state='complete')
            st.success(
                f"Backtest complete · run `{record['id']}` · "
                f"net P&L {_money(result['metrics'].get('net_profit', 0.0))}")
        else:
            _store_result(
                result, period, period_label, config, risk_cfg, float(values['capital']))
            status.update(label='Backtest failed', state='error')
            st.error(result.get('error', 'Unknown backtest error'))


def _run_all(data: pd.DataFrame, values: Dict[str, Any], config: Dict[str, Any],
             risk_cfg: Dict[str, Any], fill_model: str) -> None:
    comparator = PeriodComparisonEngine(
        BacktestEngine(data.copy(), config=config, risk_config=risk_cfg,
                       capital=float(values['capital']), fill_model_mode=fill_model),
        capital=float(values['capital']),
        config=config,
    )
    with st.status('Running all historical periods…', expanded=True) as status:
        progress = st.progress(0, text='Starting period runs')
        completed = 0
        failed = []
        periods = list(PRESET_PERIODS)
        for position, period_key in enumerate(periods, start=1):
            progress.progress(
                (position - 1) / len(periods),
                text=f"Running {LABELS[period_key]} backtest")
            result = comparator.run_period_backtest(
                period_key,
                config=dict(config),
                risk_config=dict(risk_cfg),
                capital=float(values['capital']),
                fill_model_mode=fill_model,
            )
            if result.get('success'):
                completed += 1
                _store_result(
                    result, period_key, LABELS[period_key], config, risk_cfg,
                    float(values['capital']))
            else:
                failed.append(f"{LABELS[period_key]}: {result.get('error')}")
            progress.progress(position / len(periods),
                              text=f"Finished {LABELS[period_key]}")
        progress.progress(1.0, text='All period runs finished')
        st.session_state['bt_last_run'] = {
            'timestamp': pd.Timestamp.now(tz='Asia/Kolkata').isoformat(),
            'status': 'complete' if completed else 'failed',
            'message': f"{completed} of {len(periods)} periods completed",
        }
        if completed:
            status.update(label=f"Completed {completed} of {len(periods)} periods",
                          state='complete')
            st.success(f"Completed {completed} of {len(periods)} real backtests")
        else:
            status.update(label='No periods completed', state='error')
        for message in failed:
            st.error(message)


def _render_kpis(metrics: Dict[str, Any]) -> None:
    st.subheader('Performance summary')
    cards = [
        ('Total Net P&L', _money(metrics.get('net_profit', 0.0))),
        ('Total Return %', _percent(metrics.get('return_pct', 0.0))),
        ('Win Rate %', _percent(metrics.get('win_rate', 0.0))),
        ('Profit Factor', _number(metrics.get('profit_factor', 0.0))),
        ('Total Trades', str(metrics.get('total_trades', 0))),
        ('Winning Trades', str(metrics.get('winning_trades', 0))),
        ('Losing Trades', str(metrics.get('losing_trades', 0))),
        ('Average Profit / Trade', _money(metrics.get('average_win', 0.0))),
        ('Average Loss / Trade', _money(metrics.get('average_loss', 0.0))),
        ('Expectancy', _money(metrics.get('expectancy', 0.0))),
        ('Maximum Drawdown', _money(metrics.get('max_drawdown', 0.0))),
        ('Sharpe Ratio', _number(metrics.get('sharpe_ratio', 0.0))),
        ('Sortino Ratio', _number(metrics.get('sortino_ratio', 0.0))),
        ('Average R:R', _number(metrics.get('average_rr', 0.0))),
        ('Largest Win', _money(metrics.get('largest_win', 0.0))),
        ('Largest Loss', _money(metrics.get('largest_loss', 0.0))),
        ('Total Trading Costs', _money(metrics.get('total_costs', 0.0))),
    ]
    for start in range(0, len(cards), 4):
        columns = st.columns(4)
        for column, (label, value) in zip(columns, cards[start:start + 4]):
            column.metric(label, value, border=True)


def _chart(fig: go.Figure, alt: str, key: str) -> None:
    fig.update_layout(
        template='plotly_dark',
        height=340,
        margin=dict(l=50, r=30, t=40, b=45),
        hovermode='x unified',
        legend=dict(orientation='h', yanchor='bottom', y=1.02, x=0),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    st.plotly_chart(
        fig,
        width='stretch',
        alt=alt,
        key=key,
        config={'displaylogo': False, 'scrollZoom': False},
    )


def _empty_chart(message: str) -> None:
    fig = go.Figure()
    fig.add_annotation(text=message, x=0.5, y=0.5, xref='paper', yref='paper',
                       showarrow=False, font=dict(size=14))
    fig.update_layout(template='plotly_dark', height=220)
    st.plotly_chart(fig, width='stretch', alt=message, config={'displaylogo': False})


def _render_charts(trades: List[Dict[str, Any]], capital: float) -> None:
    st.subheader('Analytics')
    frame = trades_to_frame(trades, capital)
    if frame.empty:
        st.info('No completed trades in this run, so no analytics charts can be calculated.')
        return

    equity = build_equity_curve(trades, capital)
    drawdown = build_drawdown_curve(equity)
    monthly = build_monthly_pnl(trades, capital)
    win_loss = build_win_loss_summary(trades, capital)
    directions = build_direction_stats(trades, capital)
    strategies = build_setup_stats(trades, capital)
    time_buckets = build_time_of_day_stats(trades, capital)
    r_analysis = build_r_analysis(trades, capital)

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('**Equity curve**')
            if equity.empty:
                _empty_chart('No completed trades')
            else:
                fig = go.Figure(go.Scatter(
                    x=equity['time'], y=equity['equity'], mode='lines+markers',
                    line=dict(color=ACCENT_COLOR, width=2),
                    customdata=equity['daily_pnl'],
                    hovertemplate='%{x}<br>Equity ₹%{y:,.2f}<br>P&L ₹%{customdata:,.2f}<extra></extra>'))
                fig.update_layout(title='Capital after each completed trade',
                                  xaxis_title='Exit time', yaxis_title='Equity (₹)')
                _chart(fig, 'Equity after each completed backtest trade', 'bt_chart_equity')
    with right:
        with st.container(border=True):
            st.markdown('**Drawdown**')
            if drawdown.empty:
                _empty_chart('No completed trades')
            else:
                fig = go.Figure(go.Scatter(
                    x=drawdown['time'], y=-drawdown['drawdown'], mode='lines',
                    fill='tozeroy', line=dict(color=NEGATIVE_COLOR),
                    hovertemplate='%{x}<br>Drawdown ₹%{y:,.2f}<extra></extra>'))
                fig.update_layout(title='Peak-to-trough capital drawdown',
                                  xaxis_title='Exit time', yaxis_title='Drawdown (₹)')
                _chart(fig, 'Drawdown after each completed backtest trade', 'bt_chart_drawdown')

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('**Monthly P&L**')
            fig = go.Figure(go.Bar(
                x=monthly['month'], y=monthly['net_pnl'],
                marker_color=[POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR
                              for value in monthly['net_pnl']],
                customdata=monthly['trades'],
                hovertemplate='%{x}<br>Net P&L ₹%{y:,.2f}<br>Trades %{customdata}<extra></extra>'))
            fig.update_layout(title='Realised monthly net P&L',
                              xaxis_title='Month', yaxis_title='Net P&L (₹)')
            _chart(fig, 'Monthly net P&L from completed trades', 'bt_chart_monthly')
    with right:
        with st.container(border=True):
            st.markdown('**Trade P&L distribution**')
            fig = go.Figure(go.Histogram(
                x=frame['net_pnl'], nbinsx=20, marker_color=ACCENT_COLOR,
                hovertemplate='Net P&L ₹%{x}<br>Trades %{y}<extra></extra>'))
            fig.update_layout(title='Distribution of completed trade net P&L',
                              xaxis_title='Net P&L (₹)', yaxis_title='Trades',
                              bargap=0.05)
            _chart(fig, 'Histogram of completed trade net P&L', 'bt_chart_distribution')

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('**Win / loss analysis**')
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=win_loss['outcome'], y=win_loss['trades'], name='Trades',
                marker_color=[POSITIVE_COLOR, NEGATIVE_COLOR, NEUTRAL_COLOR],
                yaxis='y', hovertemplate='%{x}<br>Trades %{y}<extra></extra>'))
            fig.add_trace(go.Bar(
                x=win_loss['outcome'], y=win_loss['net_pnl'], name='Net P&L (₹)',
                marker_color=[POSITIVE_COLOR, NEGATIVE_COLOR, NEUTRAL_COLOR],
                yaxis='y2', opacity=0.65,
                hovertemplate='%{x}<br>Net P&L ₹%{y:,.2f}<extra></extra>'))
            fig.update_layout(title='Outcome counts and realised net P&L',
                              yaxis=dict(title='Trades'),
                              yaxis2=dict(title='Net P&L (₹)', overlaying='y', side='right'),
                              barmode='group')
            _chart(fig, 'Win, loss and breakeven counts with realised P&L', 'bt_chart_winloss')
    with right:
        with st.container(border=True):
            st.markdown('**Long vs short performance**')
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=directions['direction'], y=directions['net_pnl'], name='Net P&L (₹)',
                marker_color=[POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR
                              for value in directions['net_pnl']],
                yaxis='y',
                hovertemplate='%{x}<br>Net P&L ₹%{y:,.2f}<extra></extra>'))
            fig.add_trace(go.Scatter(
                x=directions['direction'], y=directions['win_rate'], name='Win rate %',
                mode='lines+markers', yaxis='y2', line=dict(color=ACCENT_COLOR),
                hovertemplate='%{x}<br>Win rate %{y:.1f}%<extra></extra>'))
            fig.update_layout(title='Directional performance from completed trades',
                              yaxis=dict(title='Net P&L (₹)'),
                              yaxis2=dict(title='Win rate %', overlaying='y', side='right', range=[0, 100]))
            _chart(fig, 'Long and short net P&L with win rate', 'bt_chart_direction')

    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown('**Strategy performance**')
            fig = go.Figure(go.Bar(
                x=strategies['strategy'], y=strategies['net_pnl'],
                customdata=strategies['trades'],
                marker_color=[POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR
                              for value in strategies['net_pnl']],
                hovertemplate='%{x}<br>Net P&L ₹%{y:,.2f}<br>Trades %{customdata}<extra></extra>'))
            fig.update_layout(title='Net P&L by strategy',
                              xaxis_title='Strategy', yaxis_title='Net P&L (₹)')
            _chart(fig, 'Net P&L by strategy from completed trades', 'bt_chart_strategy')
    with right:
        with st.container(border=True):
            st.markdown('**Time-of-day analysis**')
            fig = go.Figure(go.Bar(
                x=time_buckets['window'], y=time_buckets['net_pnl'],
                customdata=time_buckets['trades'],
                marker_color=[POSITIVE_COLOR if value >= 0 else NEGATIVE_COLOR
                              for value in time_buckets['net_pnl']],
                hovertemplate='%{x}<br>Net P&L ₹%{y:,.2f}<br>Trades %{customdata}<extra></extra>'))
            fig.update_layout(title='Net P&L by exit-time window',
                              xaxis_title='Time window', yaxis_title='Net P&L (₹)')
            _chart(fig, 'Net P&L by six intraday time windows', 'bt_chart_time')

    with st.container(border=True):
        st.markdown('**Risk / reward analysis**')
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=r_analysis.index + 1, y=r_analysis['r_multiple'], mode='markers',
            name='Trade R multiple', marker=dict(color=ACCENT_COLOR, size=7),
            customdata=r_analysis['outcome'],
            hovertemplate='Trade %{x}<br>R %{y:.2f}<br>%{customdata}<extra></extra>'))
        fig.add_trace(go.Scatter(
            x=r_analysis.index + 1, y=r_analysis['cumulative_r'], mode='lines',
            name='Cumulative R', line=dict(color=POSITIVE_COLOR, width=2), yaxis='y2',
            hovertemplate='Trade %{x}<br>Cumulative R %{y:.2f}<extra></extra>'))
        fig.update_layout(title='Actual R multiple per trade and cumulative R',
                          xaxis_title='Trade number',
                          yaxis=dict(title='R multiple'),
                          yaxis2=dict(title='Cumulative R', overlaying='y', side='right'))
        _chart(fig, 'Actual R multiples and cumulative R from completed trades',
               'bt_chart_risk_reward')


def _render_trade_table(trades: List[Dict[str, Any]], capital: float) -> None:
    st.subheader('Trade-by-trade results')
    frame = trades_to_frame(trades, capital)
    if frame.empty:
        st.info('This completed backtest produced no trades.')
        return

    with st.expander('Trade filters', expanded=False):
        outcome_options = sorted(frame['outcome'].dropna().unique().tolist())
        direction_options = sorted(frame['direction'].dropna().unique().tolist())
        strategy_options = sorted(frame['strategy'].dropna().unique().tolist())
        reason_options = sorted(frame['exit_reason'].dropna().astype(str).unique().tolist())
        outcomes = st.multiselect('Outcome', outcome_options, default=outcome_options,
                                  key='bt_filter_outcome')
        directions = st.multiselect('Direction', direction_options, default=direction_options,
                                    key='bt_filter_direction')
        strategies = st.multiselect('Strategy', strategy_options, default=strategy_options,
                                    key='bt_filter_strategy')
        reasons = st.multiselect('Exit reason', reason_options, default=reason_options,
                                 key='bt_filter_reason')
        min_date = frame['entry_time'].min().date()
        max_date = frame['entry_time'].max().date()
        dates = st.date_input('Entry date range', value=(min_date, max_date),
                              min_value=min_date, max_value=max_date,
                              key='bt_filter_dates')

    filtered = frame.copy()
    filtered = filtered[filtered['outcome'].isin(outcomes)]
    filtered = filtered[filtered['direction'].isin(directions)]
    filtered = filtered[filtered['strategy'].isin(strategies)]
    filtered = filtered[filtered['exit_reason'].astype(str).isin(reasons)]
    if isinstance(dates, (tuple, list)) and len(dates) == 2:
        start, end = pd.Timestamp(dates[0]), pd.Timestamp(dates[1]) + pd.Timedelta(days=1)
        filtered = filtered[
            (filtered['entry_time'] >= start) & (filtered['entry_time'] < end)]

    display = pd.DataFrame({
        'Trade #': filtered['trade_number'],
        'Date': filtered['entry_time'].dt.strftime('%Y-%m-%d'),
        'Entry time': filtered['entry_time'].dt.strftime('%H:%M'),
        'Exit time': filtered['exit_time'].dt.strftime('%H:%M'),
        'Strategy': filtered['strategy'],
        'Direction': filtered['direction'],
        'Entry price': filtered['entry_price'],
        'Exit price': filtered['exit_price'],
        'Lots': filtered['lots'],
        'Quantity': filtered['quantity'],
        'Initial SL': filtered['initial_stop_loss'],
        'Final SL': filtered['final_stop'],
        'Target': filtered['target'],
        'Exit reason': filtered['exit_reason'],
        'Gross P&L': filtered['gross_pnl'],
        'Brokerage/costs': filtered['costs'],
        'Net P&L': filtered['net_pnl'],
        'R multiple': filtered['r_multiple'],
        'Holding duration': filtered['holding_minutes'],
        'AI score': filtered['ai_score'],
    }).reset_index(drop=True)

    st.caption(f"{len(display)} of {len(frame)} completed trades shown")
    numeric_columns = [
        'Entry price', 'Exit price', 'Initial SL', 'Final SL', 'Target',
        'Gross P&L', 'Brokerage/costs', 'Net P&L', 'R multiple', 'AI score',
    ]
    config = {
        column: st.column_config.NumberColumn(
            column,
            format=('%.2f' if column not in ('Gross P&L', 'Brokerage/costs', 'Net P&L')
                    else '₹%.2f'),
        )
        for column in numeric_columns
    }
    config['Holding duration'] = st.column_config.NumberColumn(
        'Holding duration', format='%.0f min')
    st.dataframe(display, hide_index=True, column_config=config, height=420,
                 alt='Completed backtest trades with prices, exits and net P&L')

    st.download_button(
        'Download filtered trades CSV',
        data=display.to_csv(index=False).encode('utf-8'),
        file_name='backtest_trades.csv',
        mime='text/csv',
        width='stretch',
        key='bt_download_trades',
    )


def _render_config_summary(record: Dict[str, Any], result: Dict[str, Any]) -> None:
    config = record.get('config', {})
    risk_cfg = record.get('risk_config', {})
    strategies = ', '.join(
        STRATEGY_LABELS.get(str(code), str(code))
        for code in (config.get('strategies') or [])) or 'All configured strategies'
    risk_per_trade = float(risk_cfg.get('risk_per_trade', 0.005))
    capital = float(record.get('capital', 0.0))
    lots = int(config.get('lots', 1))
    lot_size = int(config.get('lot_size', 25))
    data_quality = result.get('data_quality', {})
    actual_start = result.get('actual_start') or data_quality.get('start')
    actual_end = result.get('actual_end') or data_quality.get('end')
    st.table({
        'Run ID': record['id'],
        'Period': record.get('period_name', '—'),
        'Actual dates': f"{actual_start or '—'} → {actual_end or '—'}",
        'Capital': _money(capital),
        'Lots / lot size': f"{lots} × {lot_size}",
        'Total quantity': str(lots * lot_size),
        'Strategy': strategies,
        'Direction': DIRECTION_FILTERS.get(
            str(config.get('direction_filter', 'BOTH')),
            str(config.get('direction_filter', 'BOTH'))),
        'SL / target': (
            f"{config.get('sl_method', '—')} / {config.get('target_mode', '—')}"),
        'Trailing SL': 'Enabled' if config.get('enable_trailing') else 'Disabled',
        'Min R:R / AI score': (
            f"{_number(config.get('min_risk_reward', 0.0))} / "
            f"{_number(config.get('min_setup_score', 0.0), 0)}"),
        'Slippage': f"{float(config.get('slippage_pct', 0.0)) * 100:.3f}%",
        'Configured risk budget / trade': _money(capital * risk_per_trade),
        'Data source': config.get('data_source', 'unknown'),
        'Data version': config.get('data_version') or '—',
        'Completed': record.get('run_timestamp', '—'),
    })


def _render_result(record: Dict[str, Any]) -> None:
    result = record.get('result', {})
    if not result.get('success'):
        st.error(f"Backtest failed: {result.get('error', 'Unknown error')}")
        return

    metrics = result.get('metrics', {})
    trades = result.get('trades') or []
    last_run = st.session_state.get('bt_last_run', {})
    if last_run:
        st.caption(
            f"Last run: {last_run.get('timestamp', '—')} · "
            f"status: {last_run.get('status', '—')} · {last_run.get('message', '')}")
    quality = result.get('data_quality', {})
    st.caption(
        f"Data: {quality.get('data_source', 'unknown')} · "
        f"{quality.get('data_points', 0):,} candles · "
        f"{quality.get('trading_days', 0)} trading days · "
        f"missing candles: {quality.get('missing_candles', 0)}")
    _render_config_summary(record, result)
    _render_kpis(metrics)
    _render_charts(trades, float(record.get('capital', 0.0)))
    _render_trade_table(trades, float(record.get('capital', 0.0)))


def _experiment_frame(experiments: List[Dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for record in experiments:
        result = record.get('result', {})
        metrics = result.get('metrics', {}) if result.get('success') else {}
        rows.append({
            'ID': record['id'],
            'Completed': record.get('run_timestamp', ''),
            'Period': record.get('period_name', ''),
            'Actual start': result.get('actual_start') or (
                result.get('data_quality', {}).get('start') or ''),
            'Actual end': result.get('actual_end') or (
                result.get('data_quality', {}).get('end') or ''),
            'Capital': record.get('capital', 0.0),
            'Lots': record.get('config', {}).get('lots', 1),
            'Lot size': record.get('config', {}).get('lot_size', 25),
            'Trades': metrics.get('total_trades', 0),
            'Net P&L': metrics.get('net_profit', 0.0),
            'Source': record.get('config', {}).get('data_source', 'unknown'),
            'Status': 'complete' if result.get('success') else 'failed',
        })
    return pd.DataFrame(rows)


def _render_experiments() -> None:
    st.subheader('Previous backtests')
    experiments = st.session_state.get('backtest_experiments') or []
    if not experiments:
        st.info('No saved backtests yet. Each run is stored here and is never overwritten.')
        return

    overview = _experiment_frame(experiments)
    st.dataframe(
        overview,
        hide_index=True,
        height=260,
        alt='Saved backtest runs with their periods, settings and results',
        column_config={
            'Capital': st.column_config.NumberColumn('Capital', format='₹%.2f'),
            'Net P&L': st.column_config.NumberColumn('Net P&L', format='₹%.2f'),
        },
    )

    options = [record['id'] for record in experiments]
    selected_id = st.selectbox('Open a saved run', options=options, key='bt_saved_run')
    compare_ids = st.multiselect(
        'Compare two saved runs', options=options, max_selections=2,
        key='bt_compare_runs')
    if len(compare_ids) == 2:
        selected_rows = overview[overview['ID'].isin(compare_ids)].set_index('ID')
        compare_table = selected_rows[[
            'Period', 'Capital', 'Lots', 'Lot size', 'Trades', 'Net P&L', 'Source', 'Status'
        ]]
        st.dataframe(
            compare_table,
            alt='Side-by-side comparison of two saved backtest runs',
            column_config={
                'Capital': st.column_config.NumberColumn('Capital', format='₹%.2f'),
                'Net P&L': st.column_config.NumberColumn('Net P&L', format='₹%.2f'),
            },
        )
    elif compare_ids:
        st.caption('Select a second run to compare.')

    open_col, load_col, delete_col = st.columns(3)
    if open_col.button('Open selected run', key='bt_open_run', width='stretch'):
        st.session_state['bt_active_run_id'] = selected_id
        st.rerun()
    if load_col.button('Re-run with these settings', key='bt_load_settings', width='stretch'):
        record = next(item for item in experiments if item['id'] == selected_id)
        st.session_state['bt_pending_config'] = _saved_run_to_controls(record)
        st.rerun()
    if delete_col.button('Delete selected run', key='bt_delete_run', width='stretch'):
        remaining = [item for item in experiments if item['id'] != selected_id]
        st.session_state['backtest_experiments'] = remaining
        if st.session_state.get('bt_active_run_id') == selected_id:
            st.session_state['bt_active_run_id'] = (
                remaining[0]['id'] if remaining else None)
        st.rerun()


def _render_period_comparison() -> None:
    st.subheader('Period comparison')
    results = st.session_state.get('backtest_results') or {}
    table = build_comparison_table(results)
    if table.empty:
        st.info('Run one or more backtests to populate the comparison table.')
    else:
        st.dataframe(
            table,
            alt='Completed backtest metrics by period',
            column_config={
                'Net P&L': st.column_config.NumberColumn('Net P&L', format='₹%.2f'),
                'Return %': st.column_config.NumberColumn('Return %', format='%.2f'),
                'Win Rate': st.column_config.NumberColumn('Win Rate', format='%.2f'),
                'Profit Factor': st.column_config.NumberColumn('Profit Factor', format='%.2f'),
                'Expectancy': st.column_config.NumberColumn('Expectancy', format='₹%.2f'),
                'Max Drawdown': st.column_config.NumberColumn(
                    'Max Drawdown', format='₹%.2f'),
                'Sharpe Ratio': st.column_config.NumberColumn('Sharpe Ratio', format='%.2f'),
                'Total Costs': st.column_config.NumberColumn(
                    'Total Costs', format='₹%.2f'),
            },
        )


def render_backtest_page(capital: float) -> None:
    """Render the complete Backtest page from real completed runs only."""
    st.header('Historical backtesting')

    data = st.session_state.get('current_data')
    if data is None or getattr(data, 'empty', True):
        st.info('Load 5-minute NIFTY data first to run a backtest.')
        if st.button('Load demo data', key='bt_load_demo'):
            from dashboard.app import load_demo_data
            load_demo_data(st.session_state)
            st.rerun()
        return

    backtest_cfg, risk_cfg, strategy_cfg = _defaults()
    _seed_controls(data, backtest_cfg, risk_cfg, strategy_cfg)

    source = str(st.session_state.get('data_source') or 'unknown')
    st.caption(f"Loaded data: {source} · {_data_summary(data)}")
    if 'demo' in source.lower():
        st.warning('DEMO DATA (synthetic) — results are illustrative and must not be presented as real NIFTY performance.')

    st.session_state.setdefault('backtest_experiments', [])
    st.session_state.setdefault('backtest_results', {})

    with st.form('bt_configuration_form', border=True):
        st.subheader('Backtest configuration')
        period_col, start_col, end_col = st.columns(3)
        with period_col:
            st.selectbox('Period', options=list(PERIOD_OPTIONS.keys()), key='bt_period')
        show_custom = normalize_period(st.session_state['bt_period']) == 'custom'
        with start_col:
            st.date_input(
                'Custom start',
                key='bt_custom_start',
                disabled=not show_custom,
                min_value=data.index.min().date(),
                max_value=data.index.max().date(),
            )
        with end_col:
            st.date_input(
                'Custom end',
                key='bt_custom_end',
                disabled=not show_custom,
                min_value=data.index.min().date(),
                max_value=data.index.max().date(),
            )

        strategy_col, direction_col, lots_col, lot_size_col = st.columns(4)
        with strategy_col:
            st.multiselect(
                'Strategy',
                options=list(STRATEGY_CODES.keys()),
                key='bt_strategies',
            )
        with direction_col:
            st.selectbox(
                'Direction',
                options=list(DIRECTION_FILTERS.keys()),
                key='bt_direction',
            )
        with lots_col:
            st.selectbox(
                'Lots',
                options=[int(value) for value in backtest_cfg.get(
                    'lots_options', [1, 2, 3, 5, 10, 15, 20])],
                key='bt_lots',
            )
        with lot_size_col:
            st.number_input('Lot size', min_value=1, max_value=1000, step=1,
                            key='bt_lot_size')

        capital_col, risk_col, min_rr_col, score_col = st.columns(4)
        with capital_col:
            st.number_input('Capital (₹)', min_value=10000.0, max_value=100000000.0,
                            step=10000.0, key='bt_capital')
        with risk_col:
            st.number_input('Risk per trade %', min_value=0.01, max_value=10.0,
                            step=0.05, value=float(risk_cfg.get('risk_per_trade', 0.005)) * 100,
                            disabled=True, help='Set this in the sidebar Risk Settings.')
        with min_rr_col:
            st.number_input('Min R:R', min_value=1.0, max_value=10.0, step=0.1,
                            key='bt_min_rr')
        with score_col:
            st.number_input('AI score filter', min_value=0, max_value=100, step=1,
                            key='bt_min_ai_score')

        sl_col, target_col, trailing_col, validity_col = st.columns(4)
        with sl_col:
            st.selectbox('SL method', options=backtest_cfg.get(
                'sl_methods', ['ATR', 'Structure', 'Setup-specific']), key='bt_sl_method')
            st.number_input('SL ATR multiplier', min_value=0.1, max_value=10.0,
                            step=0.1, key='bt_sl_atr_mult')
        with target_col:
            st.selectbox('Target mode', options=backtest_cfg.get(
                'target_modes', ['Fixed R', 'Structure', 'Hybrid']), key='bt_target_mode')
            st.number_input('Target 1R %', min_value=1.0, max_value=100.0,
                            step=5.0, key='bt_target_pct')
        with trailing_col:
            st.toggle('Enable trailing SL', key='bt_trailing')
            st.selectbox('Trailing mode', options=backtest_cfg.get(
                'trailing_modes', ['Breakeven', 'ATR', 'Swing', 'Hybrid']),
                key='bt_trailing_mode')
            st.number_input('Trailing ATR multiplier', min_value=0.1, max_value=10.0,
                            step=0.1, key='bt_trailing_atr_mult')
            st.number_input('Breakeven at R', min_value=0.0, max_value=5.0,
                            step=0.1, key='bt_breakeven_at')
        with validity_col:
            st.number_input('Entry validity (bars)', min_value=1, max_value=20, step=1,
                            key='bt_entry_validity')
            st.caption(
                f"Quantity = {int(st.session_state['bt_lots'])} lots × "
                f"{int(st.session_state['bt_lot_size'])} = "
                f"{int(st.session_state['bt_lots']) * int(st.session_state['bt_lot_size'])}")

        with st.expander('Brokerage and slippage', expanded=False):
            cost_cols = st.columns(5)
            with cost_cols[0]:
                st.number_input('Slippage %', min_value=0.0, max_value=5.0, step=0.01,
                                key='bt_slippage_pct')
            with cost_cols[1]:
                st.number_input('Brokerage / order (₹)', min_value=0.0, step=1.0,
                                key='bt_brokerage')
            with cost_cols[2]:
                st.number_input('Exchange fee / order (₹)', min_value=0.0, step=1.0,
                                key='bt_exchange_fee')
            with cost_cols[3]:
                st.number_input('GST %', min_value=0.0, max_value=50.0, step=0.5,
                                key='bt_gst')
            with cost_cols[4]:
                st.number_input('STT % (sell side)', min_value=0.0, max_value=5.0,
                                step=0.01, key='bt_stt')

        try:
            bounds = _selected_bounds(data, _form_values())
            st.caption(
                f"Selected range: {bounds['requested_start'].date()} → "
                f"{bounds['requested_end'].date()} · available in range: "
                f"{bounds['candles']:,} candles across {bounds['trading_days']} trading days")
        except ValueError as exc:
            st.caption(f"Selected range: invalid — {exc}")

        run_col, run_all_col = st.columns([1, 1])
        run_clicked = run_col.form_submit_button(
            'Run Backtest', type='primary', width='stretch')
        run_all_clicked = run_all_col.form_submit_button(
            'Run All Periods', width='stretch')

    values = _form_values()
    effective_risk_cfg = dict(risk_cfg)
    effective_risk_cfg.update(st.session_state.get('risk_config', {}))
    capital = float(values['capital'] or capital)
    config = _build_config(values, effective_risk_cfg, strategy_cfg, capital)
    fill_model = str(backtest_cfg.get('fill_model', 'conservative'))

    if run_clicked:
        _run_single(data, values, config, effective_risk_cfg, fill_model)
    elif run_all_clicked:
        _run_all(data, values, config, effective_risk_cfg, fill_model)

    _render_period_comparison()

    active_id = st.session_state.get('bt_active_run_id')
    active = next(
        (record for record in st.session_state['backtest_experiments']
         if record['id'] == active_id),
        None,
    )
    if active is not None:
        st.divider()
        st.subheader('Active backtest result')
        _render_result(active)
    else:
        st.info('No backtest has been run yet. Configure the settings above and click Run Backtest.')

    st.divider()
    _render_experiments()
