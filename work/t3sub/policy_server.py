"""ポリシーサーバー（提出用テンプレート）

このファイルを編集して、自分のモデルを組み込んでください。
編集が必要なのは MyPolicy クラスの中身だけです。
それ以外のコード（サーバー部分、シリアライゼーション）は変更不可です。

ローカルテスト:
    pip install -r requirements.txt
    python policy_server.py                  # サーバー起動（port 8000）

    # 別ターミナルで評価実行
    python -m pipeline --server-url http://localhost:8000 --dry-run
"""

import argparse
from abc import ABC, abstractmethod

import msgpack
import numpy as np
import uvicorn
from fastapi import FastAPI, Request, Response


# ============================================================
# ポリシーのインターフェース定義（変更不可）
# MyPolicy が満たすべき get_action() / reset() の仕様を定める。
# ============================================================


class BasePolicy(ABC):
    """ポリシーの基底クラス。get_action() と reset() を実装してください。"""

    @abstractmethod
    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """観測からアクションを推論する。

        Args:

        Returns:
            action: (7,) float32 — [dx, dy, dz, droll, dpitch, dyaw, gripper]
        """
        ...

    @abstractmethod
    def reset(self, instruction: str = "") -> None:
        """エピソード開始時に呼ばれる。内部状態をリセットしてください。

        Args:
            instruction: タスクの言語指示（例: "pick up the red mug and place it on the shelf"）
        """
        ...


# ============================================================
# ここを編集する（MyPolicy の中身だけを自分のモデルに置き換える）
# ============================================================


class MyPolicy(BasePolicy):
    """T3: 学習した部品だけで動く小さな方策(人の書いた段取りの切り替えは無い)。
    1) Qwen3.5-0.8B(LoRA を焼き込み)が最初の正面の画面と指示文から、掴む物と置き場所を画面の点 + 高さで答える
    2) 部屋の種類を当てる小さな CNN が逆投影のカメラ行列を選ぶ(3 通り)
    3) DINOv2-small の上の補正器が毎 step、正面・手首の画面から物と置き場所の位置を詰める
    4) 頭(2 層の MLP)が補正器の出力・手先の状態・指示文の単語から次の手を出す"""

    def __init__(self) -> None:
        import json, os, zlib
        from pathlib import Path
        os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        import torch, torch.nn as nn
        from transformers import AutoModel, AutoModelForImageTextToText, AutoProcessor
        from concurrent.futures import ThreadPoolExecutor
        self.torch, self.zlib = torch, zlib; self.pool = ThreadPoolExecutor(1)
        D = Path(__file__).resolve().parent / "model_weights"
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"); self.dev = dev
        qdt = torch.bfloat16 if dev == "cuda" else torch.float16
        self.proc = AutoProcessor.from_pretrained(str(D / "qwen"))
        self.qwen = AutoModelForImageTextToText.from_pretrained(str(D / "qwen"), dtype=qdt).to(dev).eval(); self.qdt = qdt
        self.cams = {k: np.array(v) for k, v in json.load(open(D / "cams.json")).items()}
        self.room = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1), nn.GELU(), nn.Conv2d(16, 32, 3, 2, 1), nn.GELU(), nn.Conv2d(32, 64, 3, 2, 1), nn.GELU(), nn.Conv2d(64, 64, 3, 2, 1), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, 3))
        self.room.load_state_dict(torch.load(D / "room.pt", map_location="cpu")); self.room.to(dev).eval()
        H = torch.load(D / "sense.pt", weights_only=False, map_location="cpu")
        self.s_mu = torch.as_tensor(H["mu"], device=dev); self.s_sd = torch.as_tensor(H["sd"], device=dev); self.s_res = bool(H.get("residual"))
        self.dino = AutoModel.from_pretrained(str(D / "dinov2")).to(dev).eval(); self.P = torch.as_tensor(H["P"], device=dev); self.pmu = torch.as_tensor(H["pmu"], device=dev); self.psc = float(H["sc"]); self.G = int(H["G"])
        self.sense = _DRef(int(H["d"]), p=0.0, G=self.G).to(dev).eval(); self.sense.load_state_dict(H["net"])
        self.MEAN = torch.tensor([.485, .456, .406], device=dev)[None, :, None, None]; self.STD = torch.tensor([.229, .224, .225], device=dev)[None, :, None, None]
        K = torch.load(D / "head.pt", weights_only=False, map_location="cpu"); h = int(K["hidden"])
        self.head = nn.Sequential(nn.Linear(int(K["d_in"]), h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 7)).to(dev).eval(); self.head.load_state_dict(K["net"])
        self.h_mu = torch.as_tensor(K["mu"], device=dev); self.h_sd = torch.as_tensor(K["sd"], device=dev); self.NB = int(K["d_in"]) - 35
        print(f"T3 小さな方策: Qwen3.5-0.8B+LoRA({qdt}) / 部屋 CNN / DINOv2-small+補正器 / 頭 入力 {K['d_in']} 隠れ {h} / {dev}", flush=True)
        self.reset("")
        self._ask(np.zeros((128, 128, 3), np.uint8), "pick up the object and place it on the table")   # 暖機
        self.reset("")

    # ---- 1) 2) 最初の画面から物と置き場所の世界座標(学習時の work/t3lite/vlm_ground5.py --force-place と同じ)
    def _ask(self, raw, ins):
        import re
        from PIL import Image
        torch = self.torch; H, W = raw.shape[:2]
        q = (f"The robot must do this task: \"{ins}\". Where must the robot grasp first, and where must it place that object? "
             "Answer only JSON with the image position (0-1000) and the height in millimeters: {\"object\": <name>, \"pick\": [col, row, z], \"place\": [col, row, z] or null}.")
        txt = self.proc.apply_chat_template([{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": q}]}], add_generation_prompt=True, enable_thinking=False)
        im = Image.fromarray(np.ascontiguousarray(raw[::-1, ::-1])).resize((448, 448))
        def gen(t, n):
            x = self.proc(text=[t], images=[im], return_tensors="pt").to(self.dev)
            if "pixel_values" in x: x["pixel_values"] = x["pixel_values"].to(self.qdt)
            with torch.no_grad(): o = self.qwen.generate(**x, max_new_tokens=n, do_sample=False, pad_token_id=self.proc.tokenizer.pad_token_id or self.proc.tokenizer.eos_token_id)
            return self.proc.batch_decode(o[:, x["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        ans = gen(txt, 60)
        if re.search(r'"place"\s*:\s*null', ans):
            head = ans[:re.search(r'"place"\s*:', ans).end()] + " ["; ans = head + gen(txt + head, 24)
        with torch.no_grad():
            r = int(self.room(torch.as_tensor(np.ascontiguousarray(raw), device=self.dev).permute(2, 0, 1)[None].float() / 255).argmax(1).item())
        CM = self.cams[["KITCHEN", "LIVING_ROOM", "STUDY"][r]]
        def d3(key):
            m = re.search(rf'"{key}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', ans)
            if not m: return None
            c_, r_, z_ = [float(m.group(k)) for k in (1, 2, 3)]; u = W - 1 - c_ / 1000 * W; v = r_ / 1000 * H; z_ /= 1000
            A = np.array([[CM[0,0]-u*CM[2,0], CM[0,1]-u*CM[2,1]], [CM[1,0]-v*CM[2,0], CM[1,1]-v*CM[2,1]]]); b = -np.array([(CM[0,2]-u*CM[2,2])*z_+CM[0,3]-u*CM[2,3], (CM[1,2]-v*CM[2,2])*z_+CM[1,3]-v*CM[2,3]])
            try: return np.r_[np.linalg.solve(A, b), z_]
            except np.linalg.LinAlgError: return None
        return d3("pick"), d3("place")

    @staticmethod
    def _state8(o):
        import math
        q = np.asarray(o["robot0_eef_quat"], np.float64); w = float(np.clip(q[3], -1.0, 1.0)); den = math.sqrt(max(1.0 - w * w, 0.0))
        aa = np.zeros(3) if den < 1e-8 else q[:3] * 2.0 * math.acos(w) / den
        return np.concatenate([np.asarray(o["robot0_eef_pos"]), aa, np.asarray(o["robot0_gripper_qpos"])]).astype(np.float32)

    # ---- 3) 補正器(work/t3lite/mini3.py Sense と同じ)
    def _sense(self, o, prior):
        torch = self.torch; st = self._state8(o)[None]; e = st[:, :3]
        cond = np.concatenate([st, (prior[None, :3] - e) * 10, (prior[None, 3:6] - e) * 10], 1).astype(np.float32)
        c = (torch.as_tensor(cond, device=self.dev) - self.s_mu) / self.s_sd
        im = lambda k: torch.as_tensor(np.ascontiguousarray(o[k]), device=self.dev).permute(2, 0, 1)[None].float() / 255
        with torch.no_grad():
            x = torch.cat([im("agentview_image"), im("robot0_eye_in_hand_image")]); G = self.G
            x = (torch.nn.functional.interpolate(x, size=(G * 14, G * 14), mode="bilinear", align_corners=False) - self.MEAN) / self.STD
            h = (self.dino(pixel_values=x).last_hidden_state[:, 1:] - self.pmu) @ self.P.T; h = h.reshape(2, G, G, -1).permute(0, 3, 1, 2) / self.psc
            y = self.sense(h[:1], h[1:], c)[0].float().cpu().numpy()
        if self.s_res: y[:6] += cond[0, 8:14]
        return y[:3] / 10, y[3:6] / 10, float(y[6])

    # ---- 4) 頭の入力(work/t3lite/mini4.py see と同じ)と出力
    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        torch = self.torch; o = obs; e = np.asarray(o["robot0_eef_pos"], np.float64)
        if self.prior is None:   # 1 リクエスト 10 秒の制限に当たらないよう Qwen は別スレッドで。待つ間はその場で開いて待つ
            if self.job is None: self.job = self.pool.submit(self._ask, np.asarray(o["agentview_image"], np.uint8).copy(), self.ins)
            from concurrent.futures import TimeoutError as FutureTimeout
            try: pk, pl = self.job.result(timeout=8.0); self.job = None
            except FutureTimeout: return np.array([0, 0, 0, 0, 0, 0, -1], np.float32)
            if pk is None: self.prior = np.r_[e, e]
            else: self.prior = np.r_[pk, pl if pl is not None else pk]
        prior = self.prior; r0, r1, lf = self._sense(o, prior); w = float(o["robot0_gripper_qpos"][0]); held = lf > 0 and w > .004; oh = e + r0
        if not held: oh[:2] = prior[:2] + np.clip(oh[:2] - prior[:2], -.1, .1)
        if self.ZL is None or (not held and w > .03): self.ZL = float(oh[2])
        oh[2] = max(oh[2], self.ZL + .03) if held else min(oh[2], self.ZL + .01); r0 = oh - e
        dw = 0.0 if self.wp is None else w - self.wp; dz = 1.0 if self.zp is None else e[2] - self.zp; self.wp = w; self.zp = float(e[2])
        st = self._state8(o).copy(); st[:3] = 0
        x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), prior[:3] - e, prior[3:6] - e,
                            [self.ZL - e[2], np.tanh(lf), np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), np.clip(dw * 1000, -1, 1), np.clip(dz * 1000, -1, 1)], self.bow]).astype(np.float32)
        with torch.no_grad(): y = self.head((torch.as_tensor(x, device=self.dev) - self.h_mu) / self.h_sd).float().cpu().numpy()
        y[6] = 1.0 if y[6] > 0 else -1.0
        return np.clip(y, -1, 1).astype(np.float32)

    def reset(self, instruction: str = "") -> None:
        import re
        self.ins, self.prior, self.job, self.ZL, self.wp, self.zp = instruction, None, None, None, None, None
        self.bow = np.zeros(getattr(self, "NB", 0), np.float32)
        for w_ in re.findall(r"[a-z]+", instruction.lower()): self.bow[self.zlib.crc32(w_.encode()) % self.NB] = 1.0


class _Stream(__import__("torch").nn.Module):   # work/t3lite/refine_dino.py と同じ
    def __init__(s, d, w, dc, G=18):
        import torch, torch.nn as nn
        super().__init__(); s.a = nn.Sequential(nn.Conv2d(d + 2, w, 1), nn.GELU(), nn.Conv2d(w, w, 3, 1, 1), nn.GELU()); s.film = nn.Linear(dc, 2 * w); s.b = nn.Sequential(nn.Conv2d(w, w, 3, 1, 1), nn.GELU(), nn.Conv2d(w, w, 3, 2, 1), nn.GELU(), nn.Conv2d(w, w, 3, 2, 1), nn.GELU(), nn.Conv2d(w, w // 2, 1), nn.Flatten())
        g = torch.linspace(-1, 1, G); s.register_buffer("xy", torch.stack(torch.meshgrid(g, g, indexing="ij"))[None])
    def forward(s, x, c):
        import torch
        h = s.a(torch.cat([x, s.xy.expand(len(x), -1, -1, -1)], 1)); g, b = s.film(c).chunk(2, 1); return s.b(h * (1 + g[:, :, None, None]) + b[:, :, None, None])


class _DRef(__import__("torch").nn.Module):
    def __init__(s, d=32, w=64, dc=14, p=.1, G=18):
        import torch.nn as nn
        super().__init__(); s.w = _Stream(d, w, dc, G); s.f = _Stream(d, w, dc, G); n = (w // 2) * ((G + 3) // 4) ** 2; s.drop = nn.Dropout(p); s.m = nn.Sequential(nn.Linear(2 * n + dc, 256), nn.GELU(), nn.Dropout(p), nn.Linear(256, 256), nn.GELU()); s.o = nn.Linear(256, 7)
    def forward(s, f, w, c):
        import torch
        return s.o(s.m(torch.cat([s.drop(s.w(w, c)), s.drop(s.f(f, c)), c], 1)))


# ============================================================
# 以下は変更不可
# ============================================================


def deserialize_obs(data: bytes) -> dict[str, np.ndarray]:
    unpacked = msgpack.unpackb(data, raw=False)
    obs = {}
    for key, val in unpacked.items():
        arr = np.frombuffer(val["data"], dtype=np.dtype(val["dtype"]))
        obs[key] = arr.reshape(val["shape"]).copy()
    return obs


def serialize_action(action: np.ndarray) -> bytes:
    return msgpack.packb(
        {"data": action.astype(np.float32).tobytes()},
        use_bin_type=True,
    )


app = FastAPI(title="VLA Policy Server")
_policy: BasePolicy | None = None


def set_policy(policy: BasePolicy) -> None:
    global _policy
    _policy = policy


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/reset")
async def reset_policy(request: Request):
    body = await request.body()
    instruction = ""
    if body:
        import json
        data = json.loads(body)
        instruction = data.get("instruction", "")
    _policy.reset(instruction=instruction)
    return {"status": "ok"}


@app.post("/act")
async def act(request: Request):
    body = await request.body()
    obs = deserialize_obs(body)
    action = _policy.get_action(obs)
    return Response(
        content=serialize_action(action),
        media_type="application/x-msgpack",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", type=str, default="0.0.0.0")
    args = parser.parse_args()

    set_policy(MyPolicy())
    print(f"Policy server starting on {args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
