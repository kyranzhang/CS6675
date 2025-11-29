# simulate.py
import time
import threading
import requests
from ai_client_sdk import AIClientSDK
from state_manager import StateManager
from health_monitor import HealthMonitor

SERVERS = [
    {"id": "gpu-1", "url": "http://localhost:9001", "weight": 10.0},
    {"id": "cpu-fast-1", "url": "http://localhost:9002", "weight": 5.0},
    {"id": "cpu-slow-1", "url": "http://localhost:9003", "weight": 1.0},
]

def client_loop(client_id: str):
    sdk = AIClientSDK(
        client_id=client_id,
        coordinator_url="http://localhost:8000",
        server_list=SERVERS,
    )
    for i in range(200):  # 200 simulated requests
        request = {"type_id": i % 3, "payload": "dummy"}
        server = sdk.select_server(request)
        start = time.time()
        resp = requests.post(f"{server['url']}/handle", json=request)
        latency = time.time() - start
        sdk.on_request_complete(request, server, latency)
        sdk.train_locally()
        sdk.maybe_upload_weights(interval_sec=60)

if __name__ == "__main__":
    state_mgr = StateManager()
    for s in SERVERS:
        state_mgr.set_weight(s["id"], s["weight"])

    hm = HealthMonitor(state_mgr, SERVERS)
    threading.Thread(target=hm.run_forever, daemon=True).start()

    # Start a few simulated clients
    threads = [
        threading.Thread(target=client_loop, args=(f"client-{i}",))
        for i in range(5)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
