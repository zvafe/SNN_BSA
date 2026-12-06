"""
Multi-box Cargo Manifest FSM supporting scout (cap=1) and heavy carrier (cap=3) AMRs.
Enforces sum(cargo.values()) <= max_capacity invariant.
"""

from typing import Dict, Optional

class CargoManifest:
    def __init__(self, max_capacity: int = 1):
        self.max_capacity = max_capacity
        # cargo: ingredient -> quantity
        self.cargo: Dict[str, int] = {}

    @property
    def current_load(self) -> int:
        return sum(self.cargo.values())

    @property
    def is_full(self) -> bool:
        return self.current_load >= self.max_capacity

    @property
    def is_empty(self) -> bool:
        return self.current_load == 0

    def can_load(self, qty: int = 1) -> bool:
        return (self.current_load + qty) <= self.max_capacity

    def load(self, ingredient: str, qty: int = 1) -> bool:
        if not self.can_load(qty):
            return False
        self.cargo[ingredient] = self.cargo.get(ingredient, 0) + qty
        return True

    def unload(self, ingredient: str, qty: int = 1) -> bool:
        if ingredient not in self.cargo or self.cargo[ingredient] < qty:
            return False
        self.cargo[ingredient] -= qty
        if self.cargo[ingredient] == 0:
            del self.cargo[ingredient]
        return True

    def unload_all_matching(self, ingredient: str) -> int:
        if ingredient in self.cargo:
            qty = self.cargo.pop(ingredient)
            return qty
        return 0

    def clear(self):
        self.cargo.clear()

    def to_dict(self) -> dict:
        return {
            'cargo': dict(self.cargo),
            'current_load': self.current_load,
            'max_capacity': self.max_capacity
        }
