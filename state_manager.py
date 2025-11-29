# state_manager.py
from typing import Dict

class StateManager:
    def __init__(self):
        self.health: Dict[str, bool] = {}
        self.weight: Dict[str, float] = {}

    def set_health(self, node_id: str, is_healthy: bool):
        self.health[node_id] = is_healthy

    def get_health(self, node_id: str) -> bool:
        return self.health.get(node_id, True)

    def set_weight(self, node_id: str, weight: float):
        self.weight[node_id] = weight

    def get_weight(self, node_id: str) -> float:
        return self.weight.get(node_id, 1.0)

    def list_nodes(self):
        return list(self.weight.keys())
