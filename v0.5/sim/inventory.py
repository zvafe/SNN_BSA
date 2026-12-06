"""Warehouse storage bay inventory with atomic reservations."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple


class StorageInventory:
    """Atomic inventory manager for warehouse storage bays."""

    DEFAULT_BAY_INGREDIENT_MAP: Dict[str, str] = {
        "bay_va_1": "virginia",
        "bay_va_2": "virginia",
        "bay_bur_1": "burley",
        "bay_ori_1": "oriental",
        "bay_et_1": "et",
        "bay_et_2": "et",
        "bay_cres_1": "cres",
        "bay_cres_2": "cres",
    }

    def __init__(
        self,
        bay_ingredient_map: Optional[Dict[str, str]] = None,
        initial_stock: int = 100,
    ):
        self.bay_ingredient_map = dict(
            bay_ingredient_map or self.DEFAULT_BAY_INGREDIENT_MAP
        )
        self.bays: Dict[str, Dict[str, object]] = {}
        for bay_id, item in self.bay_ingredient_map.items():
            self.bays[bay_id] = {
                "item": item,
                "available": initial_stock,
                "reserved": 0,
            }
        self.active_reservations: Dict[str, Tuple[str, int]] = {}

    @property
    def valid_items(self) -> List[str]:
        return sorted(set(self.bay_ingredient_map.values()))

    def get_unreserved_stock(self, bay_id: str) -> int:
        if bay_id not in self.bays:
            return 0
        bay = self.bays[bay_id]
        return max(0, int(bay["available"]) - int(bay["reserved"]))  # type: ignore[arg-type]

    def find_bays_for_item(self, item: str) -> List[str]:
        return [
            bay_id
            for bay_id, data in self.bays.items()
            if data["item"] == item and self.get_unreserved_stock(bay_id) > 0
        ]

    def reserve(self, reservation_id: str, bay_id: str, qty: int = 1) -> bool:
        if bay_id not in self.bays:
            return False
        if self.get_unreserved_stock(bay_id) < qty:
            return False
        self.bays[bay_id]["reserved"] = int(self.bays[bay_id]["reserved"]) + qty  # type: ignore[arg-type]
        self.active_reservations[reservation_id] = (bay_id, qty)
        return True

    def commit_pickup(self, reservation_id: str) -> Optional[Tuple[str, str, int]]:
        if reservation_id not in self.active_reservations:
            return None
        bay_id, qty = self.active_reservations.pop(reservation_id)
        bay = self.bays[bay_id]
        bay["available"] = int(bay["available"]) - qty  # type: ignore[arg-type]
        bay["reserved"] = int(bay["reserved"]) - qty  # type: ignore[arg-type]
        return (bay_id, str(bay["item"]), qty)

    def rollback(self, reservation_id: str) -> bool:
        if reservation_id not in self.active_reservations:
            return False
        bay_id, qty = self.active_reservations.pop(reservation_id)
        bay = self.bays[bay_id]
        bay["reserved"] = max(0, int(bay["reserved"]) - qty)  # type: ignore[arg-type]
        return True
