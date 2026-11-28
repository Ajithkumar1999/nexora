"""Pure analytics helpers shared by the Backtest UI and comparison engine.

Every function derives values from completed backtest trades. Nothing here
generates sample or projected performance data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SETUP_LABELS = {
    'LIQUIDITY_SWEEP': 'Liquidity Sweep',
    'BREAKOUT_RETEST': 'Breakout Retest',
    'TREND_PULLBACK': 'Trend Pullback',
}

TIME_BUCKETS = [
    ('09:15-10:00', 9.25, 10.0),
    ('10:00-11:00', 10.0, 11.0),
    ('11:00-12:00', 11.0, 12.0),
    ('12:00-13:00', 12.0, 13.0),
    ('13:00-14:00', 13.0, 14.0),
    ('14:00-15:15', 14.0, 15.25),
]

TRADE_COLUMNS = [
    'trade_number', 'entry_time', 'exit_time', 'strategy', 'direction',
    'entry_price', 'exit_price', 'lots', 'lot_size', 'quantity',
    'initial_stop_loss', 'final_stop', 'target', 'exit_reason',
    'gross_pnl', 'costs', 'net_pnl', 'r_multiple', 'holding_minutes',
    'ai_score', 'outcome', 'return_pct',
]


def trades_to_frame(trades, capital=100000.0):
    """Normalise engine trade dictionaries into a display-ready DataFrame."""
    frame = pd.DataFrame(list(trades or []))
    if frame.empty:
        return pd.DataFrame(columns=TRADE_COLUMNS)

    for column in ('entry_time', 'exit_time'):
        if column in frame.columns:
            frame[column] = pd.to_datetime(frame[column], errors='coerce')
        else:
            frame[column] = pd.NaT

    frame.insert(0, 'trade_number', range(1, len(frame) + 1))
    frame['strategy'] = frame.get('setup_type', 'UNKNOWN').map(
        lambda value: SETUP_LABELS.get(str(value), str(value)))
    frame['costs'] = frame.get('total_costs', 0.0).astype(float)
    frame['net_pnl'] = frame.get('realized_pnl', 0.0).astype(float)
    frame['gross_pnl'] = frame.get('gross_pnl', 0.0).astype(float)
    frame['r_multiple'] = frame.get('r_multiple', 0.0).astype(float)
    frame['ai_score'] = frame.get('ai_score', frame.get('setup_score', 0)).astype(float)
    frame['initial_stop_loss'] = frame.get('initial_stop_loss', np.nan).astype(float)
    frame['final_stop'] = frame.get('final_stop', frame.get('current_stop', np.nan)).astype(float)
    frame['target'] = frame.get('target', frame.get('target_1', np.nan)).astype(float)
    frame['holding_minutes'] = frame.get('holding_minutes', 0.0).astype(float)
    frame['outcome'] = np.where(
        frame['net_pnl'] > 0, 'Win',
        np.where(frame['net_pnl'] < 0, 'Loss', 'Breakeven'))
    frame['return_pct'] = frame['net_pnl'] / float(capital) * 100.0

    for column in TRADE_COLUMNS:
        if column not in frame.columns:
            frame[column] = np.nan
    return frame[TRADE_COLUMNS].sort_values('exit_time').reset_index(drop=True)


def build_equity_curve(trades, capital=100000.0):
    """Cumulative equity after each completed trade."""
    frame = trades_to_frame(trades, capital)
    if frame.empty:
        return pd.DataFrame(columns=['time', 'daily_pnl', 'cumulative_pnl', 'equity'])

    records = []
    equity = float(capital)
    for _, trade in frame.sort_values('exit_time').iterrows():
        equity += float(trade['net_pnl'])
        records.append({
            'time': trade['exit_time'],
            'daily_pnl': float(trade['net_pnl']),
            'cumulative_pnl': equity - float(capital),
            'equity': equity,
        })
    return pd.DataFrame(records)


def build_drawdown_curve(equity_curve):
    """Drawdown amount/percent and recovery flags from an equity curve."""
    if equity_curve is None or len(equity_curve) == 0:
        return pd.DataFrame(columns=[
            'time', 'equity', 'peak', 'drawdown', 'drawdown_pct',
            'max_drawdown', 'recovered',
        ])
    curve = equity_curve.copy().reset_index(drop=True)
    peak = curve['equity'].cummax()
    curve['peak'] = peak
    curve['drawdown'] = peak - curve['equity']
    curve['drawdown_pct'] = np.where(peak > 0, curve['drawdown'] / peak * 100.0, 0.0)
    curve['max_drawdown'] = curve['drawdown'].cummax()
    curve['recovered'] = (curve['drawdown'] <= 0) & (curve['drawdown'].shift(1) > 0)
    return curve


def build_monthly_pnl(trades, capital=100000.0):
    """Monthly net P&L, trade count and return from completed trades."""
    frame = trades_to_frame(trades, capital)
    if frame.empty:
        return pd.DataFrame(columns=['month', 'net_pnl', 'trades', 'return_pct'])
    frame = frame.dropna(subset=['exit_time']).copy()
    frame['month'] = frame['exit_time'].dt.strftime('%Y-%m')
    grouped = frame.groupby('month', as_index=False).agg(
        net_pnl=('net_pnl', 'sum'), trades=('trade_number', 'count'))
    grouped['return_pct'] = grouped['net_pnl'] / float(capital) * 100.0
    return grouped.sort_values('month').reset_index(drop=True)


def build_win_loss_summary(trades, capital=100000.0):
    """Count/amount summary for wins, losses and breakeven trades."""
    frame = trades_to_frame(trades, capital)
    summary = []
    for outcome, color in (('Win', '#26a69a'), ('Loss', '#ef5350'), ('Breakeven', '#9e9e9e')):
        group = frame[frame['outcome'] == outcome]
        summary.append({
            'outcome': outcome,
            'color': color,
            'trades': int(len(group)),
            'net_pnl': float(group['net_pnl'].sum()) if len(group) else 0.0,
        })
    return pd.DataFrame(summary)


def build_direction_stats(trades, capital=100000.0):
    """Long/short comparison derived from actual trades."""
    frame = trades_to_frame(trades, capital)
    if frame.empty:
        return pd.DataFrame(columns=[
            'direction', 'trades', 'wins', 'win_rate', 'net_pnl',
            'profit_factor', 'avg_win', 'avg_loss', 'expectancy'])
    rows = []
    for direction, group in frame.groupby('direction'):
        wins = group[group['outcome'] == 'Win']
        losses = group[group['outcome'] == 'Loss']
        gross_profit = float(wins['net_pnl'].sum())
        gross_loss = abs(float(losses['net_pnl'].sum()))
        rows.append({
            'direction': direction,
            'trades': int(len(group)),
            'wins': int(len(wins)),
            'win_rate': len(wins) / len(group) * 100,
            'net_pnl': float(group['net_pnl'].sum()),
            'profit_factor': gross_profit / gross_loss if gross_loss else np.inf,
            'avg_win': float(wins['net_pnl'].mean()) if len(wins) else 0.0,
            'avg_loss': float(-losses['net_pnl'].mean()) if len(losses) else 0.0,
            'expectancy': float(group['net_pnl'].mean()),
        })
    return pd.DataFrame(rows).sort_values('direction').reset_index(drop=True)


def build_setup_stats(trades, capital=100000.0):
    """Per-strategy trades, win rate, P&L, profit factor, expectancy, drawdown."""
    frame = trades_to_frame(trades, capital)
    if frame.empty:
        return pd.DataFrame(columns=[
            'strategy', 'trades', 'win_rate', 'net_pnl', 'profit_factor',
            'expectancy', 'max_drawdown'])
    rows = []
    for strategy, group in frame.groupby('strategy'):
        group = group.sort_values('exit_time')
        wins = group[group['outcome'] == 'Win']
        losses = group[group['outcome'] == 'Loss']
        gross_profit = float(wins['net_pnl'].sum())
        gross_loss = abs(float(losses['net_pnl'].sum()))
        running = group['net_pnl'].cumsum()
        drawdown = (running.cummax() - running).max() if len(group) else 0.0
        rows.append({
            'strategy': strategy,
            'trades': int(len(group)),
            'win_rate': len(wins) / len(group) * 100,
            'net_pnl': float(group['net_pnl'].sum()),
            'profit_factor': gross_profit / gross_loss if gross_loss else np.inf,
            'expectancy': float(group['net_pnl'].mean()),
            'max_drawdown': float(drawdown),
        })
    return pd.DataFrame(rows).sort_values('strategy').reset_index(drop=True)


def build_time_of_day_stats(trades, capital=100000.0):
    """Performance by the requested six intraday time windows."""
    frame = trades_to_frame(trades, capital)
    rows = []
    for label, start, end in TIME_BUCKETS:
        group = frame[frame['exit_time'].notna()]
        minutes = group['exit_time'].dt.hour + group['exit_time'].dt.minute / 60.0
        group = group[(minutes >= start) & (minutes < end)]
        wins = int((group['outcome'] == 'Win').sum())
        rows.append({
            'window': label,
            'trades': int(len(group)),
            'wins': wins,
            'win_rate': wins / len(group) * 100 if len(group) else 0.0,
            'net_pnl': float(group['net_pnl'].sum()) if len(group) else 0.0,
            'avg_r': float(group['r_multiple'].mean()) if len(group) else 0.0,
        })
    return pd.DataFrame(rows)


def build_r_analysis(trades, capital=100000.0):
    """Trade R multiples and cumulative R."""
    frame = trades_to_frame(trades, capital)
    if frame.empty:
        return pd.DataFrame(columns=['time', 'r_multiple', 'cumulative_r', 'outcome'])
    frame = frame.sort_values('exit_time').copy()
    frame['cumulative_r'] = frame['r_multiple'].cumsum()
    frame['time'] = frame['exit_time']
    return frame[['time', 'r_multiple', 'cumulative_r', 'outcome']].reset_index(drop=True)


COMPARISON_COLUMNS = [
    'Net P&L', 'Return %', 'Trades', 'Win Rate', 'Profit Factor',
    'Expectancy', 'Max Drawdown', 'Sharpe Ratio', 'Total Costs',
]


def build_comparison_table(results):
    """Build the period comparison table from completed backtest results."""
    rows = {}
    for period, result in (results or {}).items():
        if not result or not result.get('success'):
            continue
        metrics = result.get('metrics', {})
        rows[period] = {
            'Net P&L': metrics.get('net_profit', 0.0),
            'Return %': metrics.get('return_pct', 0.0),
            'Trades': metrics.get('total_trades', 0),
            'Win Rate': metrics.get('win_rate', 0.0),
            'Profit Factor': metrics.get('profit_factor', 0.0),
            'Expectancy': metrics.get('expectancy', 0.0),
            'Max Drawdown': metrics.get('max_drawdown', 0.0),
            'Sharpe Ratio': metrics.get('sharpe_ratio', 0.0),
            'Total Costs': metrics.get('total_costs', 0.0),
        }
    frame = pd.DataFrame(rows).T
    if frame.empty:
        return pd.DataFrame(columns=COMPARISON_COLUMNS)
    return frame.reindex(columns=COMPARISON_COLUMNS)
