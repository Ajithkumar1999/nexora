"""Broker order/position reconciliation.

A network timeout is never treated as a rejection. Uncertain orders are queried
against the broker's real order book before any further action.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from .models import OrderStatus
from .order_manager import OrderManager, OrderRecord

BROKER_STATUS_MAP = {
    'PUT ORDER REQ RECEIVED': OrderStatus.PENDING,
    'VALIDATION PENDING': OrderStatus.PENDING,
    'OPEN PENDING': OrderStatus.PENDING,
    'OPEN': OrderStatus.OPEN,
    'TRIGGER PENDING': OrderStatus.OPEN,
    'COMPLETE': OrderStatus.FILLED,
    'CANCELLED': OrderStatus.CANCELLED,
    'REJECTED': OrderStatus.REJECTED,
}


@dataclass
class Discrepancy:
    kind: str
    identifier: str
    local_value: Any
    broker_value: Any
    resolution: str


def map_broker_status(raw: Optional[str]) -> OrderStatus:
    if not raw:
        return OrderStatus.UNCERTAIN
    return BROKER_STATUS_MAP.get(str(raw).upper().strip(), OrderStatus.UNCERTAIN)


def reconcile_orders(manager: OrderManager,
                     broker_orders: List[Dict[str, Any]]) -> List[Discrepancy]:
    """Compare local records with broker order book and update local state."""
    by_broker_id = {str(o.get('order_id')): o for o in broker_orders or []}
    discrepancies: List[Discrepancy] = []
    for record in manager.all_orders():
        broker_order = None
        if record.broker_order_id:
            broker_order = by_broker_id.get(str(record.broker_order_id))
        if broker_order is None:
            # An order tag may carry our internal order id when the broker id
            # was never returned (e.g. a timeout before the response).
            for value in by_broker_id.values():
                if record.intent.order_id in str(value.get('tag', '')):
                    broker_order = value
                    break
        if broker_order is None:
            if record.status in (OrderStatus.PENDING, OrderStatus.OPEN,
                                 OrderStatus.UNCERTAIN, OrderStatus.PARTIALLY_FILLED):
                discrepancies.append(Discrepancy(
                    'order_missing_at_broker', record.intent.order_id,
                    record.status.value, None,
                    'Kept UNCERTAIN; do not resubmit until broker confirms.',
                ))
            continue
        actual = map_broker_status(broker_order.get('status'))
        if actual != record.status:
            discrepancies.append(Discrepancy(
                'status_mismatch', record.intent.order_id, record.status.value,
                actual.value, 'Local status updated from broker truth.',
            ))
            try:
                manager.update(record.intent.order_id, actual,
                               broker_order_id=str(broker_order.get('order_id')))
            except Exception:
                record.status = actual
        filled = int(broker_order.get('filled_quantity') or 0)
        if filled != record.filled_quantity:
            discrepancies.append(Discrepancy(
                'fill_quantity_mismatch', record.intent.order_id,
                record.filled_quantity, filled,
                'Broker fill quantity is authoritative; review trades API.',
            ))
    return discrepancies


def reconcile_positions(local_positions: Dict[str, Dict[str, Any]],
                        broker_positions: List[Dict[str, Any]]) -> List[Discrepancy]:
    """Compare internal positions with actual broker net positions."""
    by_key = {
        f"{p.get('exchange', '')}:{p.get('tradingsymbol', '')}": p
        for p in broker_positions or []
    }
    discrepancies: List[Discrepancy] = []
    for key, local in local_positions.items():
        broker_pos = by_key.get(key)
        local_qty = int(local.get('quantity', 0))
        broker_qty = int(broker_pos.get('quantity', 0)) if broker_pos else 0
        if local_qty != broker_qty:
            discrepancies.append(Discrepancy(
                'position_quantity_mismatch', key, local_qty, broker_qty,
                'Broker position is authoritative; halt new entries and review.',
            ))
    for key in by_key:
        if key not in local_positions and int(by_key[key].get('quantity', 0)) != 0:
            discrepancies.append(Discrepancy(
                'untracked_broker_position', key, 0,
                by_key[key].get('quantity'),
                'Actual broker position not tracked locally; review manually.',
            ))
    return discrepancies
