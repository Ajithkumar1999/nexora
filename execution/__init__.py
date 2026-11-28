"""Execution adapters: paper (simulated) and live (real broker, gated)."""

from .models import (
    ExecutionIntent,
    Fill,
    OrderSide,
    OrderStatus,
    OrderType,
    SimulatedPosition,
)
from .order_manager import OrderManager, OrderStateError

__all__ = [
    'ExecutionIntent', 'Fill', 'OrderSide', 'OrderStatus', 'OrderType',
    'SimulatedPosition', 'OrderManager', 'OrderStateError',
]
