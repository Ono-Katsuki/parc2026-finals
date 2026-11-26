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

from __future__ import annotations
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
# ここを編集する（MyPolicy の中身だけを自分のモデルに置き換える）
# ============================================================

# ★ 予選 0.6 の実装をそのまま移植（OpenVLA-OFT+）。
#   本選テンプレとの差分は reset() の seed 引数のみ（本選は渡さない）。

import argparse
import io
import math
import os
from abc import ABC, abstractmethod
from pathlib import Path

import sys  # noqa: E402

import msgpack  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request, Response  # noqa: E402
from PIL import Image  # noqa: E402

_HERE = Path(__file__).resolve().parent
_VENDOR = _HERE / "vendor"
if _VENDOR.is_dir():
    sys.path.insert(0, str(_VENDOR))
_WEIGHTS = _HERE / "model_weights"
# 採点環境は外部通信が遮断される。Hub を触ると起動に失敗するので必ず offline。
os.environ.setdefault("HF_HUB_CACHE", str(_WEIGHTS / "hf_cache"))
os.environ.setdefault("HF_HOME", str(_WEIGHTS / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

POLICY_DIR = _WEIGHTS / "policy"
IMG = 224
CHUNK = 8


def quat2axisangle(quat):
    """robosuite の実装をそのまま（OFT の libero_utils.py が使っているもの）。"""
    q = np.asarray(quat, dtype=np.float64).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def _jpeg_roundtrip(a: np.ndarray) -> np.ndarray:
    """resize 前の JPEG 往復。原典は tf.image.encode_jpeg → decode_image。

    画質向上ではなく **RLDS の学習パイプラインと分布を合わせる**ためのもの。
    TF 既定の quality=95 / chroma_downsampling=True(4:2:0) に揃える。
    """
    buf = io.BytesIO()
    Image.fromarray(a).convert("RGB").save(buf, format="JPEG", quality=95, subsampling=2)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _center_crop(a: np.ndarray, crop_scale: float = 0.9) -> np.ndarray:
    """center_crop_image を numpy で厳密に再現する。

    tf.image.crop_and_resize は正規化座標＋バイリニアで、出力画素 i は
    y1*(H-1) + i*(y2-y1)*(H-1)/(out-1) に対応する（align_corners 相当）。
    PIL の box 付き resize は面積ベースで規約が違うため自前で引く。
    """
    h, w = a.shape[:2]
    f = math.sqrt(crop_scale)
    lo = (1.0 - f) / 2.0
    hi = lo + f
    ys = lo * (h - 1) + np.arange(IMG) * (hi - lo) * (h - 1) / (IMG - 1)
    xs = lo * (w - 1) + np.arange(IMG) * (hi - lo) * (w - 1) / (IMG - 1)
    y0 = np.floor(ys).astype(np.int32); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.floor(xs).astype(np.int32); x1 = np.clip(x0 + 1, 0, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    p = a.astype(np.float32)
    top = p[y0][:, x0] * (1 - wx) + p[y0][:, x1] * wx
    bot = p[y1][:, x0] * (1 - wx) + p[y1][:, x1] * wx
    return np.clip(np.round(top * (1 - wy) + bot * wy), 0, 255).astype(np.uint8)


def _prepare(a: np.ndarray) -> Image.Image:
    """prepare_images_for_vla と同じ順序: リサイズ → PIL 化 → center crop。"""
    if a.shape[:2] != (IMG, IMG):
        a = _jpeg_roundtrip(a)
        a = np.asarray(Image.fromarray(a).convert("RGB").resize((IMG, IMG), Image.LANCZOS),
                       dtype=np.uint8)
    return Image.fromarray(_center_crop(a)).convert("RGB")


# 行動の逆正規化に使う統計の選択。
#
# 本来は task の suite（libero_10 / libero_goal / libero_object / libero_spatial）で
# 切り替える値だが、**採点ハーネスは suite を渡してこない**。/reset で来るのは指示文だけで、
# そこから suite は一意に決まらない。
#
# ただし 4 suite の統計は実測でほぼ同一だったので、固定でも実害は無いと判断している。
# 統計の幅が最も広い libero_10 を既定にし、外れ値でクリップされる側に倒す。
# 環境変数で差し替えられるようにしてあるのは A/B 用（採点環境は環境変数を渡さないので、
# **既定値がそのまま本番の挙動になる**点に注意）。
UNNORM = os.environ.get("PARC_UNNORM", "libero_10")


class MyPolicy(BasePolicy):
    """OpenVLA-OFT+（7B）を LIBERO 摂動環境で動かす。"""

    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForVision2Seq, AutoProcessor
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.projectors import ProprioProjector

        self.torch = torch
        if torch.cuda.is_available():
            self.device = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"
        print(f"device={self.device} / OFT+ を読み込み中（15GB）", flush=True)

        self.proc = AutoProcessor.from_pretrained(str(POLICY_DIR), trust_remote_code=True)
        self.vla = AutoModelForVision2Seq.from_pretrained(
            str(POLICY_DIR), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            trust_remote_code=True).to(self.device).eval()

        # ★★ 監査 8/23: fork 版の双方向注意修正は SDPA 経路にしか入っていない。
        #   attention が flash/eager に解決されると**エラーなしで 71%→28% に縮退**する。
        #   起動時に殺して無音縮退を防ぐ。
        # ★ 落とさない。診断のために本番を 0 点にするのは筋が悪い（SDPA でなくても
        #   28% 相当で走る＝0 よりはるかにマシ）。採点ログは参加者に見えるので、
        #   警告を出せば同じ情報が得られる。
        _att = {type(l.self_attn).__name__ for l in self.vla.language_model.model.layers}
        if _att == {"LlamaSdpaAttention"}:
            print("[起動検証] attention = LlamaSdpaAttention（fork 修正の適用経路）", flush=True)
        else:
            print(f"★★ 警告: attention が SDPA でない: {_att}。"
                  f"fork の双方向注意が効かず 28% 相当に縮退している可能性がある", flush=True)

        # ★ 融合バックボーン（SigLIP+DINOv2）は 1 枚を 6ch で扱う。2 枚渡すので
        #   既定 1 のままだと [3,3] に割ろうとして落ちる。
        self.vla.vision_backbone.num_images_in_input = 2

        llm_dim = getattr(self.vla, "llm_dim", None) or self.vla.config.text_config.hidden_size

        def _strip(sd):   # DDP 学習の名残で module. が付いている
            return {k[len("module."):] if k.startswith("module.") else k: v
                    for k, v in sd.items()}

        self.ah = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7)
        self.ah.load_state_dict(_strip(torch.load(
            str(_WEIGHTS / "action_head--150000_checkpoint.pt"),
            map_location="cpu", weights_only=False)))
        self.ah = self.ah.to(torch.bfloat16).to(self.device).eval()

        self.pp = ProprioProjector(llm_dim=llm_dim, proprio_dim=8)
        self.pp.load_state_dict(_strip(torch.load(
            str(_WEIGHTS / "proprio_projector--150000_checkpoint.pt"),
            map_location="cpu", weights_only=False)))
        self.pp = self.pp.to(torch.bfloat16).to(self.device).eval()

        # ★ 正規化方式は決め打ちせず定数から読む（min/max と q01/q99 を取り違えた前科）
        from prismatic.vla.constants import (ACTION_PROPRIO_NORMALIZATION_TYPE,
                                             NormalizationType)
        self._q99 = ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99
        print(f"proprio 正規化 = {'q01/q99' if self._q99 else 'min/max'}", flush=True)

        self.instruction = ""
        self._chunk = None
        self._idx = 0
        self._warmup()

    # ---- 推論 ----
    def _infer(self, obs) -> np.ndarray:
        torch = self.torch
        front = np.asarray(obs["agentview_image"], dtype=np.uint8)[::-1, ::-1]
        wrist = np.asarray(obs["robot0_eye_in_hand_image"], dtype=np.uint8)[::-1, ::-1]
        ims = [_prepare(front), _prepare(wrist)]

        prompt = f"In: What action should the robot take to {self.instruction.lower()}?\nOut:"
        inputs = self.proc(prompt, ims[0]).to(self.device, dtype=torch.bfloat16)
        w = self.proc(prompt, ims[1]).to(self.device, dtype=torch.bfloat16)
        inputs["pixel_values"] = torch.cat([inputs["pixel_values"], w["pixel_values"]], dim=1)

        proprio = np.concatenate([
            np.asarray(obs["robot0_eef_pos"], dtype=np.float64).reshape(3),
            quat2axisangle(np.asarray(obs["robot0_eef_quat"], dtype=np.float64).reshape(4)),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64).reshape(2)])
        ns = self.vla.norm_stats[UNNORM]["proprio"]
        lo, hi = (np.array(ns["q01"]), np.array(ns["q99"])) if self._q99 else \
                 (np.array(ns["min"]), np.array(ns["max"]))
        proprio = np.clip(2 * (proprio - lo) / (hi - lo + 1e-8) - 1, -1, 1)

        with torch.inference_mode():
            actions, _ = self.vla.predict_action(
                **inputs, unnorm_key=UNNORM, do_sample=False,
                proprio=proprio, proprio_projector=self.pp, action_head=self.ah)
        a = np.asarray(actions, dtype=np.float32).reshape(-1, 7)

        # グリッパの規約変換。二値化してから符号を反転する。
        #   モデルの出力空間   [0, 1]   （1 が閉じる）
        #   robosuite の入力   [-1, 1]  （-1 が閉じる）
        # ★ ここを省くと掴む指令が一度も出ず、対象を押し回すだけになって 0% になる。
        #   逆正規化を通らない次元なので、統計側では直せない（action mask が False）。
        a[..., -1] = np.sign(2.0 * a[..., -1] - 1.0)
        a[..., -1] *= -1.0
        return a

    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        # ハーネスは毎ステップここを呼ぶ。再計画の頻度はサーバ側で決める。
        # 1 回の推論で 8 ステップ分（NUM_ACTIONS_CHUNK）返るので、使い切るまで再推論しない。
        # 原典は「この値と揃えないと壊れる」と警告しているため、途中で打ち切らない。
        # ★A/B 用ノブ(ローカル評価専用、提出 zip には入れない): PARC_EXEC_K step ごとに再推論(既定 8 = chunk 使い切り)
        self._nf_push(obs)
        if self._chunk is None or self._idx >= min(len(self._chunk), int(os.environ.get("PARC_EXEC_K", "8"))):
            self._chunk = self._infer(self._nf_obs(obs))
            self._idx = 0
        a = np.asarray(self._chunk[self._idx], dtype=np.float32).reshape(-1)[:7]
        self._idx += 1
        self._nf_cmd.append(float(np.sign(a[6])))
        # ★A/B 用ノブ(ローカル評価専用、提出 zip には入れない): PARC_ACT_SCALE 並進 3 次元の倍率。
        #   既定 1.0 は何もしない(09/17 の基準とビット一致させるため乗算自体を飛ばす)。[-1,1] で clip。
        s = float(os.environ.get("PARC_ACT_SCALE", "1.0"))
        if s != 1.0:
            a = a.copy()
            a[:3] = np.clip(a[:3] * s, -1.0, 1.0)
        return a

    def reset(self, instruction: str = "", seed: int | None = None) -> None:
        # ★ 空文字が来たら前エピソードの指示文が残る。採点ハーネスは常に非空を渡すので
        #   実害は無いはずだが、静かに前のタスクを解こうとする形になるので必ず気付けるようにする。
        if instruction:
            self.instruction = instruction
        elif self.instruction:
            print(f"★ /reset の instruction が空。前の指示文を維持する: "
                  f"{self.instruction[:60]!r}", flush=True)
        self._chunk = None
        self._idx = 0
        self._nf_hist = []
        self._nf_on = False
        self._nf_cmd = []
        self._nf_n = 0
        if seed is not None:
            import random
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            self.torch.manual_seed(seed)

    # ---- 観測ノイズへの守り(10/18) ----
    # 公式 rollout は方策の前に apply_observation_noise を掛けうる(pipeline/environment.py:151、
    # 画像以外の値に N(0, σ) をそのまま足す)。σ=0.01 でグリッパ開度(正規化幅 0.038)が大きく乱れ、
    # 手元の T3 で掴みが 17→10/20 に落ちた。ノイズは手先の quaternion の長さで分かる:
    # 素の sim では |‖q‖-1| ≤ 5e-8(10 万 step)、ノイズ σ では ≈ σ。検出したときだけ、直近 8 step の
    # 生の値に直線を当てはめた終点で proprio を置き換える(分散 ×0.42)。検出しなければ観測には一切触れない。
    _NF_K = 8
    _NF_TH = 1e-5
    _NF_KG = 16      # グリッパの静止区間で平均する最大本数
    _NF_SETTLE = 14  # 指令の切り替えから指が止まるまで(素の記録で 13 step で落ち着く)

    def _nf_push(self, obs) -> None:
        if not hasattr(self, "_nf_hist"):
            self._nf_hist, self._nf_on, self._nf_cmd, self._nf_n = [], False, [], 0
        self._nf_n += 1
        q = np.asarray(obs["robot0_eef_quat"], dtype=np.float64).reshape(4)
        self._nf_hist.append((np.asarray(obs["robot0_eef_pos"], dtype=np.float64).reshape(3), q,
                              np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64).reshape(2),
                              abs(float(np.linalg.norm(q)) - 1.0)))
        if len(self._nf_hist) > self._NF_KG:
            self._nf_hist.pop(0)
        if not self._nf_on and np.median([h[3] for h in self._nf_hist[-self._NF_K:]]) > self._NF_TH:
            self._nf_on = True
            print(f"★ 観測ノイズを検出(|‖q‖-1| 中央 {np.median([h[3] for h in self._nf_hist]):.1e})"
                  f" → proprio を直近 {self._NF_K} step の直線の終点に置き換える", flush=True)

    def _nf_obs(self, obs):
        if not getattr(self, "_nf_on", False) or len(self._nf_hist) < 3:
            return obs
        H = self._nf_hist[-self._NF_K:]

        def end(ys):
            ys = np.stack(ys)
            t = np.arange(len(ys), dtype=np.float64)
            w = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
            return ys.mean(0) + (w @ ys) * (t[-1] - t.mean())

        o = dict(obs)
        o["robot0_eef_pos"] = end([h[0] for h in H])
        q = end([h[1] for h in H])
        o["robot0_eef_quat"] = q / max(float(np.linalg.norm(q)), 1e-8)
        # グリッパ: 指令を最後に切り替えてから _NF_SETTLE step 以降は指が止まっている → その区間の平均(最大 16 本)。
        #   切り替え直後(指が動いている間)は直線の終点。観測 i の時点で送り済みの指令は _nf_cmd[:i]。
        n, c = self._nf_n, self._nf_cmd
        last = max([j for j in range(1, len(c)) if c[j] != c[j - 1]], default=0)
        first_steady = last + self._NF_SETTLE          # 観測の通し番号(0 始まり)
        m = min(len(self._nf_hist), n - first_steady)  # 静止区間に入っている直近の本数
        if m >= 3:
            o["robot0_gripper_qpos"] = np.stack([h[2] for h in self._nf_hist[-m:]]).mean(0)
        else:
            o["robot0_gripper_qpos"] = end([h[2] for h in H])
        return o

    def _warmup(self) -> None:
        """合成観測で 2 回まわす。cold の 1 発目は warm の数十倍かかる。"""
        dummy = {
            "agentview_image": np.zeros((128, 128, 3), np.uint8),
            "robot0_eye_in_hand_image": np.zeros((128, 128, 3), np.uint8),
            "robot0_eef_pos": np.zeros(3, np.float32),
            "robot0_eef_quat": np.array([0, 0, 0, 1], np.float32),
            "robot0_gripper_qpos": np.zeros(2, np.float32),
        }
        self.reset("pick up the object")
        for _ in range(2):
            self._chunk = None
            self.get_action(dummy)
        self.reset("")
        if self.device == "cuda":
            self.torch.cuda.synchronize()
        print("ウォームアップ完了", flush=True)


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
