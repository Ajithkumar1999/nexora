"""
AI Scoring Agent - Agent 4.

Scores setup quality and explains conflicting signals.
Produces scores from explicit features. AI cannot invent scores.
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class ScoringAgent:
    """Agent 4: Confluence Scoring Agent.
    
    Calculates setup scores from 0-100 based on explicit features.
    Hard overrides (risk engine, daily limits) override scores.
    """
    
    def __init__(self, config=None):
        self.config = config or {}
        self.score_weights = {
            'higher_timeframe_alignment': 15,
            'market_structure': 20,
            'key_level_quality': 15,
            'candle_confirmation': 20,
            'volume_confirmation': 10,
            'vwap_alignment': 10,
            'reward_risk': 10,
        }
    
    def calculate_score(self, signal_info, market_data, regime_info, setup_features):
        """Calculate setup score from 0-100 based on explicit features.
        
        Score components:
        - Higher timeframe alignment: 15 points
        - Market structure: 20 points
        - Key level quality: 15 points
        - Candle confirmation: 20 points
        - Volume confirmation: 10 points
        - VWAP alignment: 10 points
        - Reward/risk: 10 points
        
        Hard filters override scores.
        """
        score = 0
        score_breakdown = {}
        
        # 1. Higher timeframe alignment (max 15)
        # Check if regime aligns with direction
        regime = regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info
        direction = getattr(signal_info, 'direction', 'LONG')
        
        if direction == 'LONG' and regime in ['STRONG_BULLISH', 'BULLISH']:
            score += self.score_weights['higher_timeframe_alignment']
            score_breakdown['higher_timeframe_alignment'] = 15
        elif direction == 'SHORT' and regime in ['STRONG_BEARISH', 'BEARISH']:
            score += self.score_weights['higher_timeframe_alignment']
            score_breakdown['higher_timeframe_alignment'] = 15
        else:
            # Partial: sideways or conflicting
            if regime == 'SIDEWAYS':
                score += 5
                score_breakdown['higher_timeframe_alignment'] = 5
            else:
                score_breakdown['higher_timeframe_alignment'] = 0
        
        # 2. Market structure (max 20)
        # Check if structure supports the direction
        if direction == 'LONG':
            bullish_structure = market_data.get('bullish_structure', False) if isinstance(market_data, dict) else False
        else:
            bullish_structure = market_data.get('bearish_structure', False) if isinstance(market_data, dict) else False
        
        if bullish_structure:
            score += self.score_weights['market_structure']
            score_breakdown['market_structure'] = 20
        else:
            # Some structure present
            hh_ll_ratio = market_data.get('hh_minus_hl', 0) if isinstance(market_data, dict) else 0
            if hh_ll_ratio > 0:
                score += 10
                score_breakdown['market_structure'] = 10
            else:
                score_breakdown['market_structure'] = 0
        
        # 3. Key level quality (max 15)
        # Check if stop-loss is at reasonable distance from key levels
        initial_stop = getattr(signal_info, 'initial_stop_loss', None)
        entry_price = getattr(signal_info, 'entry_price', None)
        
        if initial_stop is not None and entry_price is not None:
            sl_distance = abs(entry_price - initial_stop)
            # Good SL quality: not too close, not too far, beyond obvious levels
            if sl_distance > 0.5 and sl_distance < 10:  # Reasonable range
                score += 10
                score_breakdown['key_level_quality'] = 10
            if sl_distance > 1.0:
                score += 5
                score_breakdown['key_level_quality'] += 5
            else:
                score_breakdown['key_level_quality'] = score_breakdown.get('key_level_quality', 0)
        else:
            score_breakdown['key_level_quality'] = 0
        
        # 4. Candle confirmation (max 20)
        # Check if signal has confirmation evidence
        supporting = getattr(signal_info, 'supporting_evidence', [])
        if supporting:
            # Count confirmation-related evidence
            confirmation_keywords = ['rejection', 'confirmation', 'breakout', 'retest', 'swing']
            confirmation_count = sum(1 for s in supporting 
                                   if any(kw in s.lower() for kw in confirmation_keywords))
            if confirmation_count > 0:
                # Scale: max 20 points, proportional to number of confirmations
                score += min(20, confirmation_count * 5)
                score_breakdown['candle_confirmation'] = min(20, confirmation_count * 5)
            else:
                score_breakdown['candle_confirmation'] = 5  # Base level
        else:
            score_breakdown['candle_confirmation'] = 0
        
        # 5. Volume confirmation (max 10)
        volume_ratio = market_data.get('volume_ratio', 1.0) if isinstance(market_data, dict) else 1.0
        if volume_ratio and volume_ratio > 1.0:
            # Proportional volume confirmation
            vol_score = min(10, 5 + (volume_ratio - 1.0) * 5)
            score += vol_score
            score_breakdown['volume_confirmation'] = round(vol_score, 1)
        else:
            score_breakdown['volume_confirmation'] = 0
        
        # 6. VWAP alignment (max 10)
        vwap_pct = market_data.get('price_vs_vwap_pct', 0) if isinstance(market_data, dict) else 0
        if vwap_pct is not None:
            if direction == 'LONG' and vwap_pct > 0:
                # Price above VWAP for long = good
                vwap_score = min(10, 5 + abs(vwap_pct) * 0.5)
                score += vwap_score
                score_breakdown['vwap_alignment'] = round(vwap_score, 1)
            elif direction == 'SHORT' and vwap_pct < 0:
                # Price below VWAP for short = good
                vwap_score = min(10, 5 + abs(vwap_pct) * 0.5)
                score += vwap_score
                score_breakdown['vwap_alignment'] = round(vwap_score, 1)
            else:
                # Price opposite to direction bias
                score_breakdown['vwap_alignment'] = 0
        else:
            score_breakdown['vwap_alignment'] = 0
        
        # 7. Reward/risk (max 10)
        risk_reward = getattr(signal_info, 'risk_reward', None)
        if risk_reward is not None and risk_reward > 0:
            if risk_reward >= 2.0:
                score += 10
                score_breakdown['reward_risk'] = 10
            elif risk_reward >= 1.5:
                score += 7
                score_breakdown['reward_risk'] = 7
            elif risk_reward >= 1.0:
                score += 4
                score_breakdown['reward_risk'] = 4
            elif risk_reward > 0:
                score += risk_reward * 4  # Proportional
                score_breakdown['reward_risk'] = round(risk_reward * 4, 1)
        else:
            score_breakdown['reward_risk'] = 0
        
        # Cap at 100
        score = min(score, 100)
        score = round(score, 1)
        
        return {
            'total_score': score,
            'breakdown': score_breakdown,
            'grade': self._score_to_grade(score),
        }
    
    def _score_to_grade(self, score):
        """Convert numeric score to letter grade."""
        if score >= 85:
            return 'A+'
        elif score >= 75:
            return 'Valid'
        elif score >= 65:
            return 'Watchlist'
        else:
            return 'Reject'
    
    def identify_conflicts(self, signal_info, market_data, regime_info):
        """Identify and score conflicting signals.
        
        Returns:
            List of conflict descriptions and their impact
        """
        conflicts = []
        
        direction = getattr(signal_info, 'direction', 'LONG')
        regime = regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info
        
        # Regime conflict
        if direction == 'LONG' and regime in ['STRONG_BEARISH', 'BEARISH']:
            conflicts.append({
                'type': 'regime',
                'description': f'Market in {regime} regime, long direction conflicts',
                'severity': 'high',
                'impact_on_score': -20,
            })
        
        if direction == 'SHORT' and regime in ['STRONG_BULLISH', 'BULLISH']:
            conflicts.append({
                'type': 'regime',
                'description': f'Market in {regime} regime, short direction conflicts',
                'severity': 'high',
                'impact_on_score': -20,
            })
        
        # VWAP conflict
        vwap_pct = market_data.get('price_vs_vwap_pct', 0) if isinstance(market_data, dict) else 0
        if direction == 'LONG' and vwap_pct < 0:
            conflicts.append({
                'type': 'vwap',
                'description': f'Price {vwap_pct:.1f}% below VWAP, long setup has bearish bias',
                'severity': 'medium',
                'impact_on_score': -10,
            })
        
        if direction == 'SHORT' and vwap_pct > 0:
            conflicts.append({
                'type': 'vwap',
                'description': f'Price {vwap_pct:.1f}% above VWAP, short setup has bullish bias',
                'severity': 'medium',
                'impact_on_score': -10,
            })
        
        # Structure conflict
        bullish_struct = market_data.get('bullish_structure', False) if isinstance(market_data, dict) else False
        bearish_struct = market_data.get('bearish_structure', False) if isinstance(market_data, dict) else False
        
        if direction == 'LONG' and not bullish_struct:
            conflicts.append({
                'type': 'structure',
                'description': 'No bullish structure support for long setup',
                'severity': 'medium',
                'impact_on_score': -10,
            })
        
        if direction == 'SHORT' and not bearish_struct:
            conflicts.append({
                'type': 'structure',
                'description': 'No bearish structure support for short setup',
                'severity': 'medium',
                'impact_on_score': -10,
            })
        
        # Volume conflict
        volume_ratio = market_data.get('volume_ratio', 1.0) if isinstance(market_data, dict) else 1.0
        if volume_ratio < 1.0:
            conflicts.append({
                'type': 'volume',
                'description': f'Volume below average ({volume_ratio:.2f}), weak confirmation',
                'severity': 'low',
                'impact_on_score': -5,
            })
        
        return conflicts