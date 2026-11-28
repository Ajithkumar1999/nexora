"""Order state tracking with duplicate protection and idempotency."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from .models import ALLOWED_TRANSITIONS, ExecutionIntent, Fill, OrderStatus

logger = logging.getLogger(__name__)


class OrderStateError(Exception):
    """Invalid order state transition or duplicate submission."""


@dataclass
class OrderRecord:
    intent: ExecutionIntent
    status: OrderStatus = OrderStatus.NEW
    broker_order_id: Optional[str] = None
    fills: List[Fill] = field(default_factory=list)
    status_message: str = ''
    updated_at: datetime = field(default_factory=datetime.now)

    @property
    def filled_quantity(self) -> int:
        return sum(f.quantity for f in self.fills)


class OrderManager:
    """In-process order book; never assumes a network timeout means rejection."""

    def __init__(self):
        self._orders: Dict[str, OrderRecord] = {}
        self._idempotency: Dict[str, str] = {}

    def register(self, intent: ExecutionIntent) -> OrderRecord:
        intent.validate()
        if intent.idempotency_key in self._idempotency:
            existing = self._orders[self._idempotency[intent.idempotency_key]]
            raise OrderStateError(
                f'Duplicate order blocked. Existing order {existing.intent.order_id} '
                f'has the same idempotency key.'
            )
        record = OrderRecord(intent=intent)
        self._orders[intent.order_id] = record
        self._idempotency[intent.idempotency_key] = intent.order_id
        logger.info('Registered order %s (%s %s x%s)', intent.order_id,
                    intent.side.value, intent.symbol, intent.quantity)
        return record

    def update(self, order_id: str, status: OrderStatus,
               broker_order_id: Optional[str] = None,
               fill: Optional[Fill] = None,
               message: str = '') -> OrderRecord:
        record = self._orders.get(order_id)
        if record is None:
            raise OrderStateError(f'Unknown order {order_id}')
        if status not in ALLOWED_TRANSITIONS.get(record.status, set()):
            raise OrderStateError(
                f'Invalid transition {record.status.value} -> {status.value} for {order_id}'
            )
        record.status = status
        record.status_message = message
        record.updated_at = datetime.now()
        if broker_order_id:
            record.broker_order_id = broker_order_id
        if fill:
            record.fills.append(fill)
        return record

    def get(self, order_id: str) -> Optional[OrderRecord]:
        return self._orders.get(order_id)

    def all_orders(self) -> List[OrderRecord]:
        return list(self._orders.values())

    def needs_reconciliation(self) -> List[OrderRecord]:
        """Orders in uncertain OPEN/PENDING states after timeouts."""
        return [r for r in self._orders.values()
                if r.status in (OrderStatus.UNCERTAIN, OrderStatus.PENDING,
                                OrderStatus.PARTIALLY_FILLED)]

    def mark_uncertain(self, order_id: str, reason: str = 'network timeout') -> OrderRecord:
        record = self._orders.get(order_id)
        if record is None:
            raise OrderStateError(f'Unknown order {order_id}')
        record.status = OrderStatus.UNCERTAIN
        record.status_message = reason
        record.updated_at = datetime.now()
        return record
