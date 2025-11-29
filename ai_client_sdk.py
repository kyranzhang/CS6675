# ai_client_sdk.py
import time
import random
import requests
import torch
import torch.nn as nn
import torch.optim as optim
from typing import List, Dict

class LatencyModel(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=8):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.net(x)

class AIClientSDK:
    def __init__(self, client_id: str, coordinator_url: str, server_list: List[Dict]):
        self.client_id = client_id
        self.coordinator_url = coordinator_url
        self.server_list = server_list  # [{id, url, weight}, ...]
        self.model = LatencyModel()
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.local_data = []  # list of (features, actual_latency)
        self.last_update_time = time.time()

        self.fetch_global_model()

    def fetch_global_model(self):
        try:
            resp = requests.get(f"{self.coordinator_url}/get_global_model")
            if resp.status_code == 200:
                state_dict_bytes = bytes.fromhex(resp.json()["state_dict_hex"])
                state_dict = torch.load(
                    io.BytesIO(state_dict_bytes), map_location="cpu"
                )
                self.model.load_state_dict(state_dict)
        except Exception:
            # In prototype, if coordinator is unreachable, keep local model
            pass

    def _extract_features(self, request: Dict, server: Dict) -> torch.Tensor:
        # Very simplified feature extraction
        request_type_id = request.get("type_id", 0)
        server_weight = server.get("weight", 1.0)
        recent_latency = server.get("recent_latency", 0.3)  # seconds
        hour_of_day = time.localtime().tm_hour

        x = torch.tensor(
            [request_type_id, server_weight, recent_latency, hour_of_day],
            dtype=torch.float32
        )
        return x

    def select_server(self, request: Dict) -> Dict:
        """Predict latency for each server and choose the best one."""
        self.model.eval()
        predictions = {}
        with torch.no_grad():
            for server in self.server_list:
                x = self._extract_features(request, server)
                pred = self.model(x.unsqueeze(0)).item()
                predictions[server["id"]] = pred

        chosen_id = min(predictions, key=predictions.get)
        chosen = next(s for s in self.server_list if s["id"] == chosen_id)
        return chosen

    def on_request_complete(self, request: Dict, server: Dict, actual_latency: float):
        """Store training sample."""
        x = self._extract_features(request, server)
        y = torch.tensor([actual_latency], dtype=torch.float32)
        self.local_data.append((x, y))

    def train_locally(self, epochs: int = 1, batch_size: int = 16):
        if not self.local_data:
            return

        self.model.train()
        random.shuffle(self.local_data)
        for epoch in range(epochs):
            for i in range(0, len(self.local_data), batch_size):
                batch = self.local_data[i:i + batch_size]
                xs = torch.stack([item[0] for item in batch])
                ys = torch.stack([item[1] for item in batch]).unsqueeze(1)

                self.optimizer.zero_grad()
                preds = self.model(xs)
                loss = ((preds - ys) ** 2).mean()
                loss.backward()
                self.optimizer.step()

    def maybe_upload_weights(self, interval_sec: int = 60):
        """Periodically upload updated model weights to coordinator."""
        now = time.time()
        if now - self.last_update_time < interval_sec:
            return

        # Serialize state dict
        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        state_hex = buf.getvalue().hex()

        payload = {
            "client_id": self.client_id,
            "state_dict_hex": state_hex,
        }
        try:
            requests.post(f"{self.coordinator_url}/upload_weights", json=payload)
            self.last_update_time = now
            self.local_data.clear()
        except Exception:
            # Ignore errors in prototype; client keeps working locally
            pass
