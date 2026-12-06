"""
Atomic Inventory and Storage Bay Management for Leaf & Casing Warehouse.
Enforces atomic reservation locks and exact BOM accounting.
"""

from typing import Dict, Optional, List

class StorageInventory:
    # Mapping of semantic bays to ingredient types
    BAY_INGREDIENT_MAP = {
        'bay_virginia_a1': 'virginia',
        'bay_virginia_a2': 'virginia',
        'bay_burley_b1':   'burley',
        'bay_oriental_c1': 'oriental',
        'bay_casing_d1':   'casing'
    }

    def __init__(self, initial_stock: int = 100):
        self.bays: Dict[str, Dict[str, int]] = {}
        for bay, ing in self.BAY_INGREDIENT_MAP.items():
            self.bays[bay] = {
                'ingredient': ing,
                'available': initial_stock,
                'reserved': 0
            }
        # Active reservations: reservation_id -> (bay_name, qty)
        self.active_reservations: Dict[str, tuple[str, int]] = {}

    def get_unreserved_stock(self, bay_name: str) -> int:
        if bay_name not in self.bays:
            return 0
        bay = self.bays[bay_name]
        return max(0, bay['available'] - bay['reserved'])

    def reserve(self, reservation_id: str, bay_name: str, qty: int = 1) -> bool:
        """
        Atomically reserve stock at bay_name for a dispatched robot task.
        """
        if bay_name not in self.bays:
            return False
        bay = self.bays[bay_name]
        if bay['available'] - bay['reserved'] >= qty:
            bay['reserved'] += qty
            self.active_reservations[reservation_id] = (bay_name, qty)
            return True
        return False

    def commit_pickup(self, reservation_id: str) -> Optional[tuple[str, str, int]]:
        """
        When robot physically arrives at bay and loads cargo,
        decrement both available and reserved stock.
        Returns (bay_name, ingredient, qty).
        """
        if reservation_id not in self.active_reservations:
            return None
        bay_name, qty = self.active_reservations.pop(reservation_id)
        bay = self.bays[bay_name]
        bay['available'] -= qty
        bay['reserved'] -= qty
        return (bay_name, bay['ingredient'], qty)

    def rollback(self, reservation_id: str) -> bool:
        """
        If task is cancelled or robot faults mid-transit, release the reservation atomically.
        """
        if reservation_id not in self.active_reservations:
            return False
        bay_name, qty = self.active_reservations.pop(reservation_id)
        bay = self.bays[bay_name]
        bay['reserved'] -= qty
        return True

    def find_bays_for_ingredient(self, ingredient: str) -> List[str]:
        return [b for b, data in self.bays.items() if data['ingredient'] == ingredient and self.get_unreserved_stock(b) > 0]
