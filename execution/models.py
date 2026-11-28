"""Order and position models shared by paper and live execution paths."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class OrderSide(str, Enum):
    BUY = 'BUY'
    SELL = 'SELL'


class OrderType(str, Enum):
    MARKET = 'MARKET'
    LIMIT = 'LIMIT'
    SL = 'SL'
    SL_M = 'SL-M'


class OrderStatus(str, Enum):
    NEW = 'NEW'
    PENDING = 'PENDING'
    OPEN = 'OPEN'
    PARTIALLY_FILLED = 'PARTIALLY_FILLED'
    FILLED = 'FILLED'
    CANCELLED = 'CANCELLED'
    REJECTED = 'REJECTED'
    UNCERTAIN = 'UNCERTAIN'


ALLOWED_TRANSITIONS: Dict[OrderStatus, set] = {
    OrderStatus.NEW: {OrderStatus.PENDING, OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED,
                      OrderStatus.FILLED, OrderStatus.REJECTED, OrderStatus.UNCERTAIN},
    OrderStatus.PENDING: {OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED,
                          OrderStatus.FILLED, OrderStatus.CANCELLED,
                          OrderStatus.REJECTED, OrderStatus.UNCERTAIN},
    OrderStatus.OPEN: {OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED,
                       OrderStatus.CANCELLED, OrderStatus.REJECTED, OrderStatus.UNCERTAIN},
    OrderStatus.PARTIALLY_FILLED: {OrderStatus.PARTIALLY_FILLED, OrderStatus.FILLED,
                                   OrderStatus.CANCELLED, OrderStatus.UNCERTAIN},
    OrderStatus.UNCERTAIN: {OrderStatus.OPEN, OrderStatus.PARTIALLY_FILLED,
                            OrderStatus.FILLED, OrderStatus.CANCELLED,
                            OrderStatus.REJECTED},
}


def new_order_id() -> str:
    return f'NX-{datetime.now().strftime("%Y%m%d%H%M%S")}-{uuid.uuid4().hex[:10].upper()}'


@dataclass
class ExecutionIntent:
    """A validated order intention, with an idempotency key for dedup."""

    symbol: str
    exchange: str
    side: OrderSide
    quantity: int
    order_type: OrderType = OrderType.MARKET
    price: Optional[float] = None
    trigger_price: Optional[float] = None
    product: str = 'MIS'
    mode: str = 'PAPER'
    stop_loss: Optional[float] = None
    target: Optional[float] = None
    setup_type: str = ''
    reason: str = ''
    order_id: str = field(default_factory=new_order_id)
    idempotency_key: str = ''
    created_at: datetime = field(default_factory=datetime.now)
    extra: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.idempotency_key:
            # Same intent text + numeric parameters always yields the same key,
            # so accidental double submission of one decision is rejected.
            basis = '|'.join([
                self.mode, self.exchange, self.symbol, self.side.value,
                str(self.quantity), self.order_type.value,
                f'{self.price:.4f}' if self.price is not None else '',
                f'{self.trigger_price:.4f}' if self.trigger_price is not None else '',
                self.reason,
                self.created_at.strftime('%Y-%m-%d %H:%M'),
            ])
            self.idempotency_key = uuid.uuid5(uuid.NAMESPACE_URL, basis).hex

    def validate(self) -> None:
        if self.quantity <= 0:
            raise ValueError('Quantity must be positive')
        if self.order_type in (OrderType.LIMIT, OrderType.SL, OrderType.SL_M):
            if self.price is None and self.order_type == OrderType.LIMIT:
                raise ValueError('Limit orders require a price')
            if self.order_type in (OrderType.SL, OrderType.SL_M) and self.trigger_price is None:
                raise ValueError('Stop orders require a trigger price')


@dataclass
class Fill:
    order_id: str
    quantity: int
    price: float
    timestamp: datetime
    fees: float = 0.0
    slippage: float = 0.0
    trade_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])


@dataclass
class SimulatedPosition:
    position_id: str
    symbol: str
    exchange: str
    direction: str  # LONG / SHORT
    quantity: int
    remaining_quantity: int
    entry_price: float
    stop_loss: float
    target: Optional[float]
    trailing_stop: Optional[float] = None
    entry_fees: float = 0.0
    realized_pnl: float = 0.0
    partial_exit_done: bool = False
    opened_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def effective_stop(self) -> float:
        candidates = [self.stop_loss]
        if self.trailing_stop is not None:
            candidates.append(self.trailing_stop)
        if self.direction == 'LONG':
            return max(candidates)
        return min(candidates)

    @property
    def is_open(self) -> bool:
        return self.remaining_quantity > 0
