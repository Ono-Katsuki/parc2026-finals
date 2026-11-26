import sys, numpy as np, msgpack, uvicorn
from fastapi import FastAPI, Request, Response
from PIL import Image
out = sys.argv[1]; app = FastAPI(); n = {"k": 0}
@app.get("/health")
def h(): return {"status": "ok"}
@app.post("/reset")
async def r(request: Request): return {"status": "ok"}
@app.post("/act")
async def act(request: Request):
    raw = msgpack.unpackb(await request.body(), raw=False)
    if n["k"] == 0:
        o = {k: np.frombuffer(v["data"], dtype=np.dtype(v["dtype"])).reshape(v["shape"]) for k, v in raw.items() if isinstance(v, dict) and "data" in v}
        print({k: v.shape for k, v in o.items()}, flush=True)
        Image.fromarray(np.concatenate([o["agentview_image"], o["robot0_eye_in_hand_image"]], 1).astype(np.uint8)).resize((512, 256)).save(out)
    n["k"] += 1
    return Response(content=msgpack.packb({"data": np.zeros(7, np.float32).tobytes()}, use_bin_type=True), media_type="application/x-msgpack")
uvicorn.run(app, host="127.0.0.1", port=8690, log_level="warning")
