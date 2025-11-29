sdk = AIClientSDK(
    client_id="client-1",
    coordinator_url="http://localhost:8000",
    server_list=[...]
)

request = {"type_id": 1, "payload": "..."}
server = sdk.select_server(request)
start = time.time()
resp = requests.post(f"{server['url']}/handle", json=request)
latency = time.time() - start
sdk.on_request_complete(request, server, latency)
sdk.train_locally()
sdk.maybe_upload_weights()
