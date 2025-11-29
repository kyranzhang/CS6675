import io
import torch
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List

from ai_client_sdk import LatencyModel  # reuse same model architecture

app = FastAPI()

global_model = LatencyModel()
client_updates: Dict[str, Dict] = {}  # client_id -> state_dict

class WeightUpdate(BaseModel):
    client_id: str
    state_dict_hex: str

@app.get("/get_global_model")
def get_global_model():
    buf = io.BytesIO()
    torch.save(global_model.state_dict(), buf)
    hex_str = buf.getvalue().hex()
    return {"state_dict_hex": hex_str}

@app.post("/upload_weights")
def upload_weights(update: WeightUpdate):
    # Store individual client update
    state_bytes = bytes.fromhex(update.state_dict_hex)
    buf = io.BytesIO(state_bytes)
    state_dict = torch.load(buf, map_location="cpu")
    client_updates[update.client_id] = state_dict
    return {"status": "ok"}

@app.post("/aggregate")
def aggregate():
    """Manually trigger aggregation (or do it on a timer)."""
    if not client_updates:
        return {"status": "no_updates"}

    # FedAvg: simple average of all state_dicts
    new_state = {}
    keys = list(global_model.state_dict().keys())
    for k in keys:
        tensors = [sd[k] for sd in client_updates.values()]
        new_state[k] = sum(tensors) / len(tensors)

    global_model.load_state_dict(new_state)
    client_updates.clear()
    return {"status": "aggregated", "num_clients": len(tensors)}
