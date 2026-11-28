"""Backtest Period Comparison Module.

Runs real, independent backtests for 1M/3M/6M/1Y/custom windows using the same
configured strategy, capital, lots and risk settings. No projected or sample
results are produced.
"""

from __future__ import annotations

import json
import logging
from copy import deepcopy

import pandas as pd

from backtesting.analytics import build_comparison_table
from backtesting.periods import (
    PRESET_PERIODS, normalize_period, resolve_period_bounds,
    slice_period, validate_period_data,
)

logger = logging.getLogger(__name__)


class PeriodComparisonEngine:
    """Compares backtest performance across selectable historical periods."""

    def __init__(self, backtest_engine, capital=None, config=None):
        self.backtest_engine = backtest_engine
        self.capital = float(capital or getattr(backtest_engine, 'capital', 100000.0))
        self.config = deepcopy(config or getattr(backtest_engine, 'config', {}) or {})
        self.risk_config = deepcopy(
            getattr(backtest_engine, 'risk_config', {}) or {})
        self.preset_periods = {
            key: {
                'months': info['months'],
                'description': info['label'],
            }
            for key, info in PRESET_PERIODS.items()
        }
        self.period_results = {}
        self.comparison_table = None

    def get_period_dates(self, period_str, end_date=None):
        """Return resolved bounds without mutating any data."""
        index = self.backtest_engine.data.index
        if end_date is not None:
            index = index[index <= pd.Timestamp(end_date)]
        bounds = resolve_period_bounds(index, period_str)
        return {
            'period_str': bounds['period'],
            'requested_months': PRESET_PERIODS.get(bounds['period'], {}).get('months'),
            'requested_start': bounds['requested_start'],
            'actual_start': bounds['actual_start'],
            'actual_end': bounds['actual_end'],
            'end_date': bounds['requested_end'],
            'description': bounds['label'],
            'trading_days': bounds['trading_days'],
            'candles': bounds['candles'],
        }

    def run_period_backtest(self, period_str, custom_start=None, custom_end=None,
                            **backtest_kwargs):
        """Run a fresh backtest for one period and return its real result."""
        period = normalize_period(period_str)
        period_data, bounds = slice_period(
            self.backtest_engine.data, period, custom_start, custom_end)

        valid, message = validate_period_data(period_data)
        if not valid:
            return {
                'period': period,
                'period_name': bounds['label'],
                'success': False,
                'error': message,
                'metrics': {},
                'trades': [],
                'trade_count': 0,
                'data_quality': {
                    'data_points': len(period_data),
                    'trading_days': bounds['trading_days'],
                },
            }

        config = deepcopy(self.config)
        config.update(backtest_kwargs.pop('config', {}))
        # Engine-level arguments must not leak into the strategy config.
        risk_config = backtest_kwargs.pop('risk_config', self.risk_config)
        run_capital = float(backtest_kwargs.pop('capital', self.capital))
        config.update(backtest_kwargs)
        fill_model_mode = config.pop('fill_model_mode', 'conservative')

        from backtesting.engine import BacktestEngine
        engine = BacktestEngine(
            data=period_data,
            config=config,
            risk_config=risk_config,
            capital=run_capital,
            fill_model_mode=fill_model_mode,
        )
        result = engine.run_backtest()
        result.update({
            'period': period,
            'period_name': bounds['label'],
            'actual_start': bounds['actual_start'].isoformat() if bounds['actual_start'] else None,
            'actual_end': bounds['actual_end'].isoformat() if bounds['actual_end'] else None,
            'requested_start': bounds['requested_start'].isoformat(),
            'requested_end': bounds['requested_end'].isoformat(),
            'num_trading_days': bounds['trading_days'],
            'data_points': bounds['candles'],
        })
        self.period_results[period] = result
        self.comparison_table = build_comparison_table(self.period_results)
        return result

    def run_all_periods(self, custom_start=None, custom_end=None,
                        **backtest_kwargs):
        """Run all four preset periods with identical settings."""
        for period in PRESET_PERIODS:
            self.run_period_backtest(
                period, custom_start=None, custom_end=None, **backtest_kwargs)
        if custom_start is not None and custom_end is not None:
            self.run_period_backtest(
                'custom', custom_start=custom_start, custom_end=custom_end,
                **backtest_kwargs)
        self.comparison_table = build_comparison_table(self.period_results)
        return self.comparison_table

    def _build_comparison_table(self, results=None):
        """Backward-compatible wrapper around the shared comparison builder."""
        return build_comparison_table(
            results if results is not None else self.period_results)

    def get_period_result(self, period_str):
        """Get backtest result for a specific period."""
        return self.period_results.get(normalize_period(period_str))

    def export_results(self, filepath):
        """Export comparison results and full period results as JSON/CSV."""
        from backtesting.engine import BacktestEngine

        export_data = {
            'comparison_table': (
                self.comparison_table.to_dict()
                if self.comparison_table is not None else None),
            'period_results': BacktestEngine._json_safe(self.period_results),
            'capital': self.capital,
        }
        if filepath.endswith('.json'):
            with open(filepath, 'w', encoding='utf-8') as handle:
                json.dump(export_data, handle, indent=2, default=str)
        elif filepath.endswith('.csv') and self.comparison_table is not None:
            self.comparison_table.to_csv(filepath)
        else:
            json_path = filepath.rsplit('.', 1)[0] + '.json' if '.' in filepath else filepath + '.json'
            with open(json_path, 'w', encoding='utf-8') as handle:
                json.dump(export_data, handle, indent=2, default=str)
        logger.info('Backtest comparison exported to %s', filepath)
        return export_data
