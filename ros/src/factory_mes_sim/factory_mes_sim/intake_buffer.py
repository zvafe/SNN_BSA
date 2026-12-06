"""
Intake Buffer Dynamics and Production Depletion for Primary Tobacco Lines.
Simulates continuous buffer consumption, starvation time accumulation, and urgency.
"""

from typing import Dict, List, Tuple

class PrimaryLineBuffer:
    def __init__(self,
                 line_id: str,
                 recipe_ingredients: List[str],
                 capacity_per_ingredient: float = 10.0,
                 initial_fill_ratio: float = 0.5,
                 drain_rate_per_sec: float = 0.05):
        self.line_id = line_id
        self.recipe_ingredients = recipe_ingredients
        self.capacity = capacity_per_ingredient
        self.drain_rate = drain_rate_per_sec

        # Current buffer level per ingredient: ing -> float
        self.buffers: Dict[str, float] = {
            ing: capacity_per_ingredient * initial_fill_ratio
            for ing in recipe_ingredients
        }

        # Starvation time accumulated per ingredient and total
        self.starvation_time_per_ing: Dict[str, float] = {ing: 0.0 for ing in recipe_ingredients}
        self.total_starvation_time: float = 0.0

    def step(self, dt: float):
        """
        Advance simulation by dt seconds. Depletes buffer and accumulates starvation if empty.
        """
        line_starving = False
        for ing in self.recipe_ingredients:
            if self.buffers[ing] > 0.0:
                self.buffers[ing] = max(0.0, self.buffers[ing] - self.drain_rate * dt)
            if self.buffers[ing] <= 0.0:
                self.starvation_time_per_ing[ing] += dt
                line_starving = True

        if line_starving:
            self.total_starvation_time += dt

    def receive_delivery(self, ingredient: str, qty: float):
        if ingredient in self.buffers:
            self.buffers[ingredient] = min(self.capacity, self.buffers[ingredient] + qty)

    def get_time_to_starvation(self, ingredient: str) -> float:
        if ingredient not in self.buffers or self.drain_rate <= 0:
            return 999.0
        return self.buffers[ingredient] / self.drain_rate

    def get_urgency(self, ingredient: str, safety_threshold_ratio: float = 0.3) -> float:
        """
        Urgency ratio: 0.0 when buffer is full, approaches 1.0 at threshold, > 1.0 when starved.
        """
        if ingredient not in self.buffers:
            return 0.0
        fill_ratio = self.buffers[ingredient] / self.capacity
        if fill_ratio <= 0.0:
            return 2.0  # High urgency when completely starving
        if fill_ratio < safety_threshold_ratio:
            return 1.0 + (safety_threshold_ratio - fill_ratio) / safety_threshold_ratio
        return (1.0 - fill_ratio) / (1.0 - safety_threshold_ratio) * 0.5

    def get_status(self) -> dict:
        return {
            'line_id': self.line_id,
            'buffers': {k: round(v, 2) for k, v in self.buffers.items()},
            'starvation_time': round(self.total_starvation_time, 2),
            'starving': any(v <= 0.0 for v in self.buffers.values())
        }
