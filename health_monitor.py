# health_monitor.py
import time
import requests
from state_manager import StateManager

class HealthMonitor:
    def __init__(self, state_mgr: StateManager, nodes):
        self.state_mgr = state_mgr
        self.nodes = nodes  # [{id, url, weight}, ...]

    def run_forever(self, interval_sec: int = 5):
        while True:
            for node in self.nodes:
                try:
                    resp = requests.get(f"{node['url']}/health", timeout=1.0)
                    is_healthy = resp.status_code == 200 and resp.json().get("healthy", True)
                except Exception:
                    is_healthy = False
                self.state_mgr.set_health(node["id"], is_healthy)
            time.sleep(interval_sec)
