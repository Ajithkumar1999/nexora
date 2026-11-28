#!/usr/bin/env python3
"""Fix all remaining relative import issues across the project."""

import os
import re

# Map of file paths to import fixes
fixes = {
    # trade_management files
    "D:/nexora/trade_management/initial_stop.py": [
        (r'from \.\.indicators\.atr import calculate_atr', 'from indicators.atr import calculate_atr'),
        (r'from \.\.indicators', 'from indicators'),
    ],
    "D:/nexora/trade_management/trailing_stop.py": [
        (r'from \.\.industries', 'from trade_management'),  # placeholder
    ],
    "D:/nexora/trade_management/target_manager.py": [
        (r'from \.\.', 'from trade_management'),
    ],
    "D:/nexora/trade_management/position_manager.py": [
        (r'from \.\.', 'from trade_management'),
    ],
    "D:/nexora/trade_management/trade_state.py": [
        (r'from \.\.', 'from trade_management'),
    ],
    # AI files
    "D:/nexora/ai/context_agent.py": [
        (r'from \.\.', 'from ai'),
    ],
    "D:/nexora/ai/setup_agent.py": [
        (r'from \.\.', 'from ai'),
    ],
    "D:/nexora/ai/scoring_agent.py": [
        (r'from \.\.', 'from ai'),
    ],
    "D:/nexora/ai/risk_agent.py": [
        (r'from \.\.', 'from risk'),
    ],
    "D:/nexora/ai/journal_agent.py": [
        (r'from \.\.', 'from ai'),
    ],
    # Backtesting files
    "D:/nexora/backtesting/engine.py": [
        (r'from \.', 'from backtesting'),
    ],
    "D:/nexora/backtesting/period_comparison.py": [
        (r'from \.', 'from backtesting'),
    ],
}

# Apply fixes
for file_path, patterns in fixes.items():
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        for old, new in patterns:
            content = re.sub(old, new, content)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(content)
        print(f"Fixed: {os.path.basename(file_path)}")
    except Exception as e:
        print(f"Error fixing {os.path.basename(file_path)}: {e}")

print("\nImport fix complete")