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
    wave: int = 1
    released: bool = True
    release_time: float = 0.0
    deadline_time: Optional[float] = None
    completed_time: Optional[float] = None


@dataclass
class Batch:
    """Ordered production batch containing one or more BatchItems."""

    queue_order: int
    batch_id: int
    items: List[BatchItem] = field(default_factory=list)
    pipe_delay: float = 10.0
    wave2_window: float = 25.0
    wave1_deadline: Optional[float] = None
    wave2_triggered: bool = False
    wave2_released: bool = False
    wave2_release_time: Optional[float] = None
    wave2_deadline: Optional[float] = None
    completed_time: Optional[float] = None

    @property
    def is_completed(self) -> bool:
        return all(item.status == "COMPLETED" for item in self.items)

    @property
    def wave1_items(self) -> List[BatchItem]:
        return [item for item in self.items if item.wave == 1]

    @property
    def wave2_items(self) -> List[BatchItem]:
        return [item for item in self.items if item.wave == 2]

    @property
    def wave1_completed(self) -> bool:
        w1 = self.wave1_items
        return len(w1) > 0 and all(item.status == "COMPLETED" for item in w1)

    @property
    def pending_items(self) -> List[BatchItem]:
        return [
            item for item in self.items
            if item.status == "PENDING" and item.released
        ]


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

    def add_jti_batch(
        self,
        batch_id: int,
        wave1_items: Sequence[str],
        wave2_items: Sequence[str],
        queue_order: int,
        pipe_delay: float = 10.0,
        wave1_deadline: Optional[float] = None,
        wave2_window: float = 25.0,
    ) -> Batch:
        """Add a 2-wave JTI Primary batch (Wave 1 -> cp1_start, Wave 2 -> cp2_in)."""
        batch_items: List[BatchItem] = []
        idx = 0
        for item_name in wave1_items:
            if self.valid_items is not None and item_name not in self.valid_items:
                raise ValueError(f"Invalid Wave 1 item '{item_name}'")
            batch_items.append(
                BatchItem(
                    item=item_name,
                    at_location="cp1_start",
                    item_uid=f"b{batch_id}_w1_i{idx}",
                    wave=1,
                    released=True,
                    release_time=0.0,
                    deadline_time=wave1_deadline,
                )
            )
            idx += 1

        for item_name in wave2_items:
            if self.valid_items is not None and item_name not in self.valid_items:
                raise ValueError(f"Invalid Wave 2 item '{item_name}'")
            batch_items.append(
                BatchItem(
                    item=item_name,
                    at_location="cp2_in",
                    item_uid=f"b{batch_id}_w2_i{idx}",
                    wave=2,
                    released=False,
                    release_time=float("inf"),
                    deadline_time=None,
                )
            )
            idx += 1

        batch = Batch(
            queue_order=queue_order,
            batch_id=batch_id,
            items=batch_items,
            pipe_delay=pipe_delay,
            wave2_window=wave2_window,
            wave1_deadline=wave1_deadline,
        )
        self.batches.append(batch)
        self.batches.sort(key=lambda b: b.queue_order)
        return batch

    def update_waves(self, sim_time: float) -> List[int]:
        """Trigger and release coupled Wave 2 items when Wave 1 completes + T_pipe.

        Returns list of batch_ids whose Wave 2 was newly released at this tick.
        """
        newly_released: List[int] = []
        for batch in self.batches:
            if batch.is_completed and batch.completed_time is None:
                batch.completed_time = sim_time

            w2 = batch.wave2_items
            if not w2:
                continue

            if not batch.wave2_triggered and batch.wave1_completed:
                batch.wave2_triggered = True
                batch.wave2_release_time = sim_time + batch.pipe_delay
                batch.wave2_deadline = batch.wave2_release_time + batch.wave2_window

            if (
                batch.wave2_triggered
                and not batch.wave2_released
                and batch.wave2_release_time is not None
                and sim_time >= batch.wave2_release_time
            ):
                batch.wave2_released = True
                for item in w2:
                    item.released = True
                    item.release_time = sim_time
                    item.deadline_time = batch.wave2_deadline
                newly_released.append(batch.batch_id)

        return newly_released

    def get_pending_items(self, strict_fifo_batch: bool = False) -> List[BatchItem]:
        """Return released pending items in queue order.

        If strict_fifo_batch is True, only items from the earliest incomplete batch
        are returned; otherwise all released pending items ordered by queue_order are returned.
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
            "| Queue Order | Batch ID | Wave | Items Needed | At Location |",
            "| :---: | :---: | :---: | :---: | :---: |",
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
                    f"| {q_col} | {b_col} | W{item.wave} | {item.item} | {item.at_location} |"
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


LEAF_ITEMS: Tuple[str, ...] = ("virginia", "burley", "oriental")
ADDITIVE_ITEMS: Tuple[str, ...] = ("et", "cres")


def generate_jti_shift_batches(
    num_batches: int = 5,
    rng: Optional[np.random.Generator] = None,
    start_batch_id: int = 200,
    base_pipe_delay: float = 10.0,
    base_wave2_window: float = 22.0,
    base_wave1_cadence: float = 28.0,
) -> BatchQueue:
    """Generate a 5-batch JTI Primary shift with 2 coupled waves per batch.

    Wave 1 (cp1_start): 2-3 leaf boxes (virginia, burley, oriental).
    Wave 2 (cp2_in): 2 additive boxes (et, cres), triggered after Wave 1
    completes + T_pipe with +/-20% randomized process noise.
    """
    generator = rng or np.random.default_rng()
    queue = BatchQueue(
        valid_items=LEAF_ITEMS + ADDITIVE_ITEMS,
        valid_locations=("cp1_start", "cp2_in"),
    )

    for order_idx in range(1, num_batches + 1):
        batch_id = start_batch_id + order_idx
        n_w1 = int(generator.integers(2, 4))  # 2 or 3 leaf boxes
        w1_items = [str(generator.choice(LEAF_ITEMS)) for _ in range(n_w1)]

        # Wave 2: always at least 1 ET and 1 CRES (optionally 1 extra)
        w2_items = ["et", "cres"]
        if float(generator.random()) < 0.35:
            w2_items.append(str(generator.choice(ADDITIVE_ITEMS)))

        pipe_delay = float(base_pipe_delay * generator.uniform(0.80, 1.20))
        wave2_window = float(base_wave2_window * generator.uniform(0.80, 1.20))
        wave1_deadline = float(order_idx * base_wave1_cadence * generator.uniform(0.85, 1.15))

        queue.add_jti_batch(
            batch_id=batch_id,
            wave1_items=w1_items,
            wave2_items=w2_items,
            queue_order=order_idx,
            pipe_delay=pipe_delay,
            wave1_deadline=wave1_deadline,
            wave2_window=wave2_window,
        )

    return queue
