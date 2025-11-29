# server_node.py
import time
import random
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

class Request(BaseModel):
    type_id: int
    payload: str = ""

# Parameters for this node
NODE_ID = "gpu-1"
BASE_LATENCY = 0.05   # 50ms baseline, e.g., GPU
JITTER = 0.02         # random jitter

healthy = True

@app.get("/health")
def health():
    return {"node_id": NODE_ID, "healthy": healthy}

@app.post("/handle")
def handle(req: Request):
    # Simulate processing time
    delay = BASE_LATENCY + random.uniform(0, JITTER)
    time.sleep(delay)
    return {"node_id": NODE_ID, "status": "ok", "processing_time": delay}
