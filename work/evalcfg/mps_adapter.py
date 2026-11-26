#!/usr/bin/env python3
"""collect_dpo.py の HTTP 形式を、提出物の policy_server.py に橋渡しするだけのアダプタ。

★ 推論そのものは書かない。提出物の `MyPolicy` を import して呼ぶ。
  画像の回転・JPEG往復・center crop・proprio の規格化・グリッパの整形は
  すべて提出物側の実装が実行される。ここで再実装すると「評価したもの」と
  「提出するもの」が別物になる。

★ unnorm_key はハーネスが suite を送ってくるが **無視する**。
  提出物は libero_10 固定なので、評価もそれに合わせないと本番と食い違う。

★ 置き場所について。最初 /tmp に置いていたが Mac の再起動で消えた
  （2026-08-14、v4 の評価が 20/70 で中断）。以後プロジェクト内に置く。

    python mps_adapter.py --pkg <展開した提出物のディレクトリ> --port 8210
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, Request

ap = argparse.ArgumentParser()
ap.add_argument("--pkg", required=True, help="提出物を展開したディレクトリ")
ap.add_argument("--port", type=int, default=8210)
a = ap.parse_args()

PKG = Path(a.pkg).resolve()
sys.path.insert(0, str(PKG / "vendor"))
spec = importlib.util.spec_from_file_location("submitted_policy", PKG / "policy_server.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["submitted_policy"] = mod
spec.loader.exec_module(mod)

print(f"提出物を読み込む: {PKG}", flush=True)
print(f"UNNORM = {mod.UNNORM}（ハーネスの suite は無視＝提出物と同じ挙動）", flush=True)
policy = mod.MyPolicy()

app = FastAPI()


@app.post("/")
async def act(request: Request):
    d = json.loads(await request.body())
    obs = {
        "agentview_image": np.asarray(d["agentview"], dtype=np.uint8),
        "robot0_eye_in_hand_image": np.asarray(d["wrist"], dtype=np.uint8),
        "robot0_eef_pos": np.asarray(d["state"][0:3], dtype=np.float64),
        "robot0_eef_quat": np.asarray(d["state"][3:7], dtype=np.float64),
        "robot0_gripper_qpos": np.asarray(d["state"][7:9], dtype=np.float64),
    }
    policy.instruction = d["task"]
    try:
        chunk = policy._infer(obs)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"error": f"{type(e).__name__}: {e}"}
    return {"actions": np.asarray(chunk, dtype=np.float32).tolist()}


@app.get("/health")
def health():
    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")
