"""Batch Queue model, Markdown renderer, and random valid batch generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class BatchItem:
    """Single item-to-delivery-station request inside a batch."""

    item: str
    at_location: str
    status: str = "PENDING"  # PENDING | ASSIGNED | COMPLETED
    assigned_robot: Optional[str] = None
    source_bay: Optional[str] = None
    item_uid: str = ""


@dataclass
class Batch:
    """Ordered production batch containing one or more BatchItems."""

    queue_order: int
    batch_id: int
    items: List[BatchItem] = field(default_factory=list)

    @property
    def is_completed(self) -> bool:
        return all(item.status == "COMPLETED" for item in self.items)

    @property
    def pending_items(self) -> List[BatchItem]:
        return [item for item in self.items if item.status == "PENDING"]


class BatchQueue:
    """FIFO queue of production batches with validation and Markdown rendering."""

    def __init__(
        self,
        valid_items: Optional[Iterable[str]] = None,
        valid_locations: Optional[Iterable[str]] = None,
    ):
        self.valid_items = set(valid_items) if valid_items is not None else None
        self.valid_locations = set(valid_locations) if valid_locations is not None else None
        self.batches: List[Batch] = []

    def add_batch(
        self,
        batch_id: int,
        items_spec: Sequence[Tuple[str, str]],
        queue_order: Optional[int] = None,
    ) -> Batch:
        order = queue_order if queue_order is not None else (len(self.batches) + 1)
        batch_items: List[BatchItem] = []
        for idx, (item_name, location) in enumerate(items_spec):
            if self.valid_items is not None and item_name not in self.valid_items:
                raise ValueError(
                    f"Item '{item_name}' does not exist in warehouse. Valid: {sorted(self.valid_items)}"
                )
            if self.valid_locations is not None and location not in self.valid_locations:
                raise ValueError(
                    f"Delivery location '{location}' is not a real delivery point. Valid: {sorted(self.valid_locations)}"
                )
            batch_items.append(
                BatchItem(
                    item=item_name,
                    at_location=location,
                    item_uid=f"b{batch_id}_i{idx}",
                )
            )
        batch = Batch(queue_order=order, batch_id=batch_id, items=batch_items)
        self.batches.append(batch)
        self.batches.sort(key=lambda b: b.queue_order)
        return batch

    def get_pending_items(self, strict_fifo_batch: bool = False) -> List[BatchItem]:
        """Return pending items in queue order.

        If strict_fifo_batch is True, only items from the earliest incomplete batch
        are returned; otherwise all pending items ordered by queue_order are returned.
        """
        pending: List[BatchItem] = []
        for batch in self.batches:
            if batch.is_completed:
                continue
            pending.extend(batch.pending_items)
            if strict_fifo_batch and pending:
                break
        return pending

    @property
    def is_all_completed(self) -> bool:
        return all(b.is_completed for b in self.batches)

    def to_markdown_table(self) -> str:
        lines = [
            "# Batch Queue",
            "",
            "| Queue Order | Batch ID | Items Needed | At Location |",
            "| :---: | :---: | :---: | :---: |",
        ]
        for batch in self.batches:
            for idx, item in enumerate(batch.items):
                if idx == 0:
                    q_col = f"**{batch.queue_order}**"
                    b_col = f"**{batch.batch_id}**"
                else:
                    q_col = ""
                    b_col = ""
                lines.append(
                    f"| {q_col} | {b_col} | {item.item} | {item.at_location} |"
                )
        return "\n".join(lines)


def generate_random_batches(
    valid_items: Sequence[str],
    valid_delivery_points: Sequence[str],
    num_batches: int = 3,
    min_items_per_batch: int = 2,
    max_items_per_batch: int = 4,
    rng: Optional[np.random.Generator] = None,
    start_batch_id: int = 100,
) -> BatchQueue:
    """Generate a BatchQueue with random orders using only real items & delivery points."""
    if not valid_items:
        raise ValueError("valid_items must not be empty")
    if not valid_delivery_points:
        raise ValueError("valid_delivery_points must not be empty")

    generator = rng or np.random.default_rng()
    queue = BatchQueue(valid_items=valid_items, valid_locations=valid_delivery_points)

    used_ids = set()
    for order_idx in range(1, num_batches + 1):
        batch_id = start_batch_id + int(generator.integers(1, 900))
        while batch_id in used_ids:
            batch_id += 1
        used_ids.add(batch_id)

        n_items = int(generator.integers(min_items_per_batch, max_items_per_batch + 1))
        items_spec = [
            (
                str(generator.choice(valid_items)),
                str(generator.choice(valid_delivery_points)),
            )
            for _ in range(n_items)
        ]
        queue.add_batch(batch_id=batch_id, items_spec=items_spec, queue_order=order_idx)

    return queue
