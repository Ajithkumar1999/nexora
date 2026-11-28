"""
AI Journal Analysis Agent - Agent 6.

Analyzes historical performance to identify:
- Losing setup types
- Best market regimes
- Best trading hours
- Weak entry conditions
- Poor exit behavior
- Overtrading
- Missed opportunities

The AI must not automatically change strategy parameters based on recent results.
Any change requires controlled testing.
"""

import numpy as np
import pandas as pd
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class JournalAnalysisAgent:
    """Agent 6: Journal Analysis Agent.
    
    Analyzes trade journal data to identify patterns, weaknesses,
    and opportunities for improvement. Changes require controlled testing.
    """
    
    def __init__(self, config=None):
        self.config = config or {}
    
    def analyze(self, trade_journal, total_trades=None):
        """Analyze trade journal for patterns and insights.
        
        Args:
            trade_journal: List of trade dicts or DataFrame
            total_trades: Total number of trades in the journal
            
        Returns:
            Dict with analysis findings
        """
        if not trade_journal:
            return {'error': 'No trade data provided'}
        
        # Convert to DataFrame if list of dicts
        if isinstance(trade_journal, list):
            df = pd.DataFrame(trade_journal)
        elif isinstance(trade_journal, pd.DataFrame):
            df = trade_journal.copy()
        else:
            df = pd.DataFrame(trade_journal)
        
        if df.empty:
            return {'error': 'Trade DataFrame is empty'}
        
        # Ensure required columns exist
        required_cols = ['direction', 'realized_pnl', 'setup_type', 'market_regime', 
                         'entry_price', 'initial_stop_loss', 'exit_reason']
        for col in required_cols:
            if col not in df.columns:
                df[col] = None
        
        # Ensure realized_pnl is numeric
        df['realized_pnl'] = pd.to_numeric(df['realized_pnl'], errors='coerce')
        df['setup_type'] = df['setup_type'].fillna('unknown')
        df['market_regime'] = df['market_regime'].fillna('unknown')
        df['direction'] = df['direction'].fillna('unknown')
        df['exit_reason'] = df['exit_reason'].fillna('unknown')
        
        # Basic performance stats
        total = len(df)
        wins = df[df['realized_pnl'] > 0]
        losses = df[df['realized_pnl'] < 0]
        breakevens = df[df['realized_pnl'] == 0]
        
        win_rate = len(wins) / total * 100 if total > 0 else 0
        total_profit = df['realized_pnl'].sum()
        
        # Analysis by setup type
        setup_analysis = {}
        for setup in df['setup_type'].unique():
            setup_trades = df[df['setup_type'] == setup]
            setup_wins = len(setup_trades[setup_trades['realized_pnl'] > 0])
            setup_losses = len(setup_trades[setup_trades['realized_pnl'] < 0])
            setup_total = len(setup_trades)
            setup_wr = setup_wins / setup_total * 100 if setup_total > 0 else 0
            setup_pnl = setup_trades['realized_pnl'].sum()
            
            setup_analysis[setup] = {
                'trades': setup_total,
                'win_rate': round(setup_wr, 1),
                'net_pnl': round(setup_pnl, 2),
                'wins': setup_wins,
                'losses': setup_losses,
                'avg_win': round(setup_trades[setup_trades['realized_pnl'] > 0]['realized_pnl'].mean(), 2) 
                           if len(setup_trades[setup_trades['realized_pnl'] > 0]) > 0 else 0,
                'avg_loss': round(setup_trades[setup_trades['realized_pnl'] < 0]['realized_pnl'].abs().mean(), 2) 
                            if len(setup_trades[setup_trades['realized_pnl'] < 0]) > 0 else 0,
            }
        
        # Analysis by market regime
        regime_analysis = {}
        for regime in df['market_regime'].unique():
            regime_trades = df[df['market_regime'] == regime]
            regime_wins = len(regime_trades[regime_trades['realized_pnl'] > 0])
            regime_total = len(regime_trades)
            regime_wr = regime_wins / regime_total * 100 if regime_total > 0 else 0
            regime_pnl = regime_trades['realized_pnl'].sum()
            
            regime_analysis[regime] = {
                'trades': regime_total,
                'win_rate': round(regime_wr, 1),
                'net_pnl': round(regime_pnl, 2),
                'wins': regime_wins,
            }
        
        # Analysis by direction
        direction_analysis = {}
        for direction in df['direction'].unique():
            dir_trades = df[df['direction'] == direction]
            dir_wins = len(dir_trades[dir_trades['realized_pnl'] > 0])
            dir_total = len(dir_trades)
            dir_wr = dir_wins / dir_total * 100 if dir_total > 0 else 0
            dir_pnl = dir_trades['realized_pnl'].sum()
            
            direction_analysis[direction] = {
                'trades': dir_total,
                'win_rate': round(dir_wr, 1),
                'net_pnl': round(dir_pnl, 2),
                'wins': dir_wins,
            }
        
        # Analysis by exit reason
        exit_analysis = {}
        for reason in df['exit_reason'].unique():
            reason_trades = df[df['exit_reason'] == reason]
            exit_analysis[reason] = {
                'trades': len(reason_trades),
                'net_pnl': round(reason_trades['realized_pnl'].sum(), 2),
                'win_rate': round(len(reason_trades[reason_trades['realized_pnl'] > 0]) / len(reason_trades) * 100, 1) if len(reason_trades) > 0 else 0,
            }
        
        # Consecutive loss analysis
        consecutive_losses = 0
        max_consecutive = 0
        current_streak = 0
        
        # Sort by trade order (assuming they're in order)
        for pnl in df['realized_pnl']:
            if pnl < 0:
                current_streak += 1
                consecutive_losses += 1
                max_consecutive = max(max_consecutive, current_streak)
            else:
                current_streak = 0
        
        # Best and worst setups
        best_setup = max(setup_analysis.items(), key=lambda x: x[1]['win_rate'] if x[1]['trades'] > 5 else 0) if setup_analysis else None
        worst_setup = min(setup_analysis.items(), key=lambda x: x[1]['win_rate'] if x[1]['trades'] > 5 else 999) if setup_analysis else None
        
        # Best and worst regimes
        best_regime = max(regime_analysis.items(), key=lambda x: x[1]['win_rate'] if x[1]['trades'] > 5 else 0) if regime_analysis else None
        worst_regime = min(regime_analysis.items(), key=lambda x: x[1]['win_rate'] if x[1]['trades'] > 5 else 999) if regime_analysis else None
        
        # Time-of-day analysis (if timestamp available)
        hour_analysis = {}
        if 'entry_timestamp' in df.columns:
            try:
                df['entry_hour'] = pd.to_datetime(df['entry_timestamp']).dt.hour
                for hour in range(24):
                    hour_trades = df[df['entry_hour'] == hour]
                    if len(hour_trades) > 0:
                        hour_wins = len(hour_trades[hour_trades['realized_pnl'] > 0])
                        hour_analysis[hour] = {
                            'trades': len(hour_trades),
                            'win_rate': round(hour_wins / len(hour_trades) * 100, 1),
                            'net_pnl': round(hour_trades['realized_pnl'].sum(), 2),
                        }
            except:
                pass
        
        # Compile findings
        findings = {
            'total_trades': total,
            'win_rate': round(win_rate, 2),
            'total_profit': round(total_profit, 2),
            'setup_analysis': setup_analysis,
            'regime_analysis': regime_analysis,
            'direction_analysis': direction_analysis,
            'exit_analysis': exit_analysis,
            'max_consecutive_losses': max_consecutive,
            'best_setup': {
                'type': best_setup[0] if best_setup else None,
                'win_rate': best_setup[1]['win_rate'] if best_setup else 0,
                'trades': best_setup[1]['trades'] if best_setup else 0,
            } if setup_analysis else None,
            'worst_setup': {
                'type': worst_setup[0] if worst_setup else None,
                'win_rate': worst_setup[1]['win_rate'] if worst_setup else 100,
                'trades': worst_setup[1]['trades'] if worst_setup else 0,
            } if setup_analysis else None,
            'best_regime': {
                'regime': best_regime[0] if best_regime else None,
                'win_rate': best_regime[1]['win_rate'] if best_regime else 0,
                'trades': best_regime[1]['trades'] if best_regime else 0,
            } if regime_analysis else None,
            'worst_regime': {
                'regime': worst_regime[0] if worst_regime else None,
                'win_rate': worst_regime[1]['win_rate'] if worst_regime else 100,
                'trades': worst_regime[1]['trades'] if worst_regime else 0,
            } if regime_analysis else None,
            'hour_analysis': hour_analysis,
            'insights': self._generate_insights(setup_analysis, regime_analysis, exit_analysis),
        }
        
        return findings
    
    def _generate_insights(self, setup_analysis, regime_analysis, exit_analysis):
        """Generate human-readable insights from the analysis."""
        insights = []
        
        # Best/worst setups
        for setup, data in setup_analysis.items():
            if data['trades'] >= 3:
                if data['win_rate'] >= 60:
                    insights.append(f"Setup '{setup}' shows excellent win rate ({data['win_rate']}%) with {data['trades']} trades")
                elif data['win_rate'] < 40:
                    insights.append(f"Setup '{setup}' has low win rate ({data['win_rate']}%) - consider reducing size or avoiding")
        
        # Best/worst regimes
        for regime, data in regime_analysis.items():
            if data['trades'] >= 3:
                if data['win_rate'] >= 60:
                    insights.append(f"Market regime '{regime}' is profitable ({data['win_rate']}% win rate, {data['trades']} trades)")
                elif data['win_rate'] < 40:
                    insights.append(f"Market regime '{regime}' is challenging ({data['win_rate']}% win rate) - reduce exposure")
        
        # Exit behavior insights
        for reason, data in exit_analysis.items():
            if data['trades'] >= 3:
                if data['win_rate'] < 40:
                    insights.append(f"Exit reason '{reason}' results in losing trades ({data['win_rate']}% win rate) - review exit strategy")
        
        # Consecutive losses warning
        if len(setup_analysis) > 0 and any(d['trades'] for d in setup_analysis.values()):
            total_loss_trades = sum(d['losses'] for d in setup_analysis.values())
            if total_loss_trades > 10:
                insights.append(f"High number of losing trades ({total_loss_trades}) - review risk management and setup quality")
        
        return insights