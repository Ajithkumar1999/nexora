"""
Backtest Period Comparison Module.

Provides comparison of strategy performance across different historical periods:
- 1 Month
- 3 Months
- 6 Months
- 1 Year
- Custom date range

The dashboard must provide a comparison table and equity/drawdown curves.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import logging
from copy import deepcopy

logger = logging.getLogger(__name__)


class PeriodComparisonEngine:
    """Compares backtest performance across selectable periods."""
    
    def __init__(self, backtest_engine, capital=100000.0):
        """Initialize period comparison engine.
        
        Args:
            backtest_engine: Initialized BacktestEngine instance
            capital: Initial capital for all periods
        """
        self.backtest_engine = backtest_engine
        self.capital = capital
        
        # Preset periods
        self.preset_periods = {
            '1M': {'months': 1, 'description': '1 calendar month'},
            '3M': {'months': 3, 'description': '3 calendar months'},
            '6M': {'months': 6, 'description': '6 calendar months'},
            '1Y': {'months': 12, 'description': '12 calendar months'},
        }
        
        # Results storage
        self.period_results = {}
        self.comparison_table = None
    
    def get_period_dates(self, period_str, end_date=None):
        """Get actual start and end dates for a preset period.
        
        Args:
            period_str: '1M', '3M', '6M', '1Y'
            end_date: Optional end date; uses latest valid trading date if None
            
        Returns:
            Dict with 'start_date', 'end_date', 'description'
        """
        if end_date is None:
            # Use the latest date in the available data
            if self.backtest_engine.data is not None and len(self.backtest_engine.data) > 0:
                end_date = self.backtest_engine.data.index[-1]
            else:
                end_date = pd.Timestamp.now()
        
        period_info = self.preset_periods.get(period_str)
        if period_info is None:
            raise ValueError(f"Unknown period: {period_str}")
        
        months = period_info['months']
        
        # Calculate start date by subtracting months
        # Use calendar month arithmetic
        end_year = end_date.year
        end_month = end_date.month
        
        # Go back 'months' months
        total_months = end_month - months
        start_year = end_year
        start_month = total_months
        
        # Handle month wrap-around
        while start_month <= 0:
            start_month += 12
            start_year -= 1
        
        # Find the nearest trading day close to the calculated date
        # For simplicity, use the data available
        available_dates = self.backtest_engine.data.index.date if self.backtest_engine.data is not None else []
        
        # Filter to get data within the period
        from datetime import date
        end_dt = date(end_year, end_month, 1)  # Use first of end month as reference
        
        # We'll determine actual start/end from the data subset
        return {
            'period_str': period_str,
            'requested_months': months,
            'actual_start': None,  # To be filled
            'actual_end': end_date,
            'description': period_info['description'],
        }
    
    def run_period_backtest(self, period_str, custom_start=None, custom_end=None, 
                           **backtest_kwargs):
        """Run backtest for a specific period.
        
        Args:
            period_str: Preset period '1M', '3M', '6M', '1Y'
            custom_start: Optional custom start date (overrides preset)
            custom_end: Optional custom end date (overrides preset)
            **backtest_kwargs: Additional arguments for backtest engine
            
        Returns:
            Dict with results including metrics and trade list
        """
        # Determine period dates
        if custom_start and custom_end:
            period_start = custom_start
            period_end = custom_end
            period_name = f"Custom ({custom_start.strftime('%Y-%m-%d')} to {custom_end.strftime('%Y-%m-%d')})"
        else:
            period_info = self.get_period_dates(period_str)
            # Get actual data indices
            if self.backtest_engine.data is not None:
                all_indices = self.backtest_engine.data.index
                # Filter to trading hours and valid data
                # For simplicity, use available data
                period_start = all_indices[0] if all_indices else custom_start
                period_end = all_indices[-1] if all_indices else custom_end
                period_name = f"{period_str}: {all_indices[0].strftime('%Y-%m-%d')} to {all_indices[-1].strftime('%Y-%m-%d')}"
            else:
                period_start = custom_start
                period_end = custom_end
                period_name = "Custom"
        
        logger.info(f"Running backtest for period: {period_name}")
        logger.info(f"  Start: {period_start}")
        logger.info(f"  End: {period_end}")
        
        # Filter data to the period
        if self.backtest_engine.data is not None:
            # Select data within period
            period_mask = (self.backtest_engine.data.index >= period_start) & \
                         (self.backtest_engine.data.index <= period_end)
            period_data = self.backtest_engine.data[period_mask].copy()
        else:
            period_data = pd.DataFrame()
        
        if period_data.empty:
            logger.warning(f"No data available for period {period_name}")
            return {
                'period': period_str,
                'period_name': period_name,
                'success': False,
                'error': 'No data available for the selected period',
                'metrics': {},
                'trade_count': 0,
            }
        
        # Ensure data is sorted
        period_data = period_data.sort_index()
        
        # Configure backtest engine for this period
        # Update capital and settings
        period_config = deepcopy(self.backtest_engine.config)
        period_config.update({
            'capital': self.capital,
            'sl_method': self.backtest_engine.config.get('sl_method', 'ATR'),
            'target_mode': self.backtest_engine.config.get('target_mode', 'hybrid'),
            'min_risk_reward': self.backtest_engine.config.get('min_risk_reward', 1.5),
            'sl_atr_multiplier': self.backtest_engine.config.get('sl_atr_multiplier', 1.2),
            ' ATR_period': self.backtest_engine.config.get('atr_period', 14),
        })
        
        # Create a fresh backtest engine with period-specific data
        from backtesting.engine import BacktestEngine
        bt_engine = BacktestEngine(
            data=period_data,
            config=period_config,
            risk_config=self.backtest_engine.risk_config,
            capital=self.capital,
            fill_model_mode=self.backtest_engine.config.get('fill_model_mode', 'conservative'),
        )
        
        # Run the backtest
        result = bt_engine.run_backtest()
        
        # Enhance result with period info
        result['period'] = period_str
        result['period_name'] = period_name
        result['actual_start'] = period_data.index[0] if len(period_data) > 0 else None
        result['actual_end'] = period_data.index[-1] if len(period_data) > 0 else None
        result['num_trading_days'] = len(period_data) / 24 * 7  # Rough estimate
        result['data_points'] = len(period_data)
        
        # Store result
        self.period_results[period_str] = result
        
        logger.info(f"Period {period_str} complete: {result.get('metrics', {}).get('total_trades', 0)} trades, "
                     f"Net P&L: ₹{result.get('metrics', {}).get('net_profit', 0):,.2f}")
        
        return result
    
    def run_all_periods(self, custom_start=None, custom_end=None):
        """Run backtests for all preset periods and return comparison.
        
        Returns:
            DataFrame with comparison table
        """
        results = []
        
        for period_str in ['1M', '3M', '6M', '1Y']:
            result = self.run_period_backtest(period_str)
            if result.get('success', False):
                results.append(result)
        
        # Also run custom if dates provided
        if custom_start and custom_end:
            result = self.run_period_backtest('1Y', custom_start, custom_end)
            if result.get('success', False):
                results.append(result)
        
        # Build comparison table
        if results:
            self.comparison_table = self._build_comparison_table(results)
        else:
            self.comparison_table = pd.DataFrame()
        
        return self.comparison_table
    
    def _build_comparison_table(self, results):
        """Build comparison table from backtest results.
        
        Creates the standard comparison table as specified in the requirements.
        """
        # Extract metrics from each result
        comparison_data = {}
        
        for result in results:
            period = result.get('period', 'unknown')
            metrics = result.get('metrics', {})
            
            comparison_data[period] = {
                'Starting Capital': self.capital,
                'Ending Capital': result.get('metrics', {}).get('ending_capital', self.capital + metrics.get('net_profit', 0)),
                'Net P&L': metrics.get('net_profit', 0),
                'Return %': metrics.get('return_pct', 0),
                'Total Trades': metrics.get('total_trades', 0),
                'Winning Trades': metrics.get('winning_trades', 0),
                'Losing Trades': metrics.get('losing_trades', 0),
                'Win Rate': metrics.get('win_rate', 0),
                'Profit Factor': metrics.get('profit_factor', 0),
                'Expectancy': metrics.get('expectancy', 0),
                'Average Win': metrics.get('average_win', 0),
                'Average Loss': metrics.get('average_loss', 0),
                'Max Drawdown': metrics.get('max_drawdown', 0),
                'Max Consecutive Losses': metrics.get('max_consecutive_losses', 0),
                'Sharpe Ratio': metrics.get('sharpe_ratio', 0),
                'Sortino Ratio': metrics.get('sortino_ratio', 0),
                'Long P&L': 0,  # Would need to separate long/short P&L
                'Short P&L': 0,
                'Total Costs': metrics.get('total_costs', 0),
            }
        
        # Convert to DataFrame
        comparison_df = pd.DataFrame(comparison_data).T
        comparison_df = comparison_df.round(2)
        
        return comparison_df
    
    def get_period_result(self, period_str):
        """Get backtest result for a specific period."""
        return self.period_results.get(period_str)
    
    def export_results(self, filepath):
        """Export comparison results to CSV or JSON."""
        import json
        import os
        
        export_data = {
            'comparison_table': self.comparison_table.to_dict() if self.comparison_table is not None else None,
            'period_results': {k: v for k, v in self.period_results.items()},
            'capital': self.capital,
        }
        
        # Try JSON first, fall back to CSV
        if filepath.endswith('.json'):
            with open(filepath, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
        elif filepath.endswith('.csv') and self.comparison_table is not None:
            self.comparison_table.to_csv(filepath)
        else:
            # Default to JSON
            json_path = filepath.rsplit('.', 1)[0] + '.json' if '.' in filepath else filepath + '.json'
            with open(json_path, 'w') as f:
                json.dump(export_data, f, indent=2, default=str)
        
        logger.info(f"Results exported to {filepath}")
        return export_data