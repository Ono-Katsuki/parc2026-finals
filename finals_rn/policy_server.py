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
        self._t_first = None   # 時間の安全弁はウォームアップの後、最初の評価から数える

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

    TE_M = 0.01
    PH_R0 = 0.6534      # 局面ゲート: 最新チャンクの予測速度の谷(min/中央)の基準(T1 記録の 30% 点)
    PH_MNEW = 1.5       # λ=1 で重み × exp(−1.5·age)(age は最新 0)
    PH_RATE = 0.3       # λ の 1 step の変化の上限(段差を作らない)
    PH_POST = 15        # 送ったグリッパの切替から 15 step は最新へ寄せる(掴んだ直後の持ち上げ)
    TE_BUDGET_SEC = 45 * 60
    GV_MU = 1.0
    GV_EPS = 0.15

    def _te_on(self) -> bool:
        import time as _time
        if getattr(self, "_t_first", None) is None:
            self._t_first = _time.monotonic()
        if _time.monotonic() - self._t_first > self.TE_BUDGET_SEC:
            if not getattr(self, "_te_off_logged", False):
                print("[後処理] 経過時間が上限を超えたので 8 step ごとの実行に戻す", flush=True)
                self._te_off_logged = True
            return False
        return True

    def _te_action(self, obs) -> np.ndarray:
        """★ 10/12 毎 step 推論。位置は重なった予測の平均(exp(−0.01·i)、i=0 が最古)だが、決めどころ(最新チャンクの予測速度の谷・
        3 step 以内のグリッパ切替・切替から 15 step)では λ で連続に最新の予測へ寄せる。グリッパと回転は平均せず最新の予測。
        手元 80 課題: 平均化だけだと掴む前に閉じる・持ち上げと瓶の傾きが遅れて隣の物に当たる、を直すための形。全タスク共通・決定論的。"""
        t = self._te_t
        self._te_buf.append((t, np.asarray(self._infer(obs), dtype=np.float32).reshape(-1, 7)))
        self._te_buf = [(t0, c) for t0, c in self._te_buf if 0 <= t - t0 < len(c)]
        preds = np.stack([c[t - t0] for t0, c in self._te_buf])   # 古い順
        w = np.exp(-self.TE_M * np.arange(len(preds)))
        newc = self._te_buf[-1][1]; v = np.linalg.norm(newc[:, :3], axis=1); rr = v.min() / (np.median(v) + 1e-6)
        gs = np.sign(newc[:, 6]); gsw = next((k for k in range(1, len(gs)) if gs[k] != gs[0]), 99)
        tgt = max(1.0 if gsw <= 3 else 0.0, float(np.clip((self.PH_R0 - rr) / self.PH_R0, 0, 1)))
        if self._ph_since < self.PH_POST:
            tgt = 1.0
        self._ph_lam += float(np.clip(tgt - self._ph_lam, -self.PH_RATE, self.PH_RATE))
        w = w * np.exp(-self._ph_lam * self.PH_MNEW * np.arange(len(preds))[::-1])
        a = (preds * w[:, None]).sum(0) / w.sum()
        g = a[6]
        a[6] = np.sign(g) if g != 0 else preds[-1, 6]
        ng = np.sign(preds[-1, 6])
        self._ph_since = 0 if (self._ph_lastg is not None and ng != self._ph_lastg) else self._ph_since + 1
        self._ph_lastg = ng
        a[3:6] = preds[-1, 3:6]                                   # 回転は最新(平均すると持った物の傾きが遅れる)
        if preds[-1, 6] != 0:
            a[6] = ng                                             # グリッパも最新(平均すると開閉が早まる)
        self._te_t += 1
        return a.astype(np.float32)

    def _groove(self, r: np.ndarray) -> np.ndarray:
        """★ 10/10 GROOVE(arXiv 2609.13695)の簡易版: 新しいチャンクの腕 6 次元を、直前に送った 2 つの行動を境界条件にして
        Σ||2 階差分||² + μ Σ||累積のずれ||² を最小化(各次元独立の 8×8 連立方程式)。グリッパの開閉の前後 w step は μ を大きくしてずらさない。
        最後に累積のずれが ε を超えたら元へ引き戻す(比例縮小)。推論回数は変えない。
        提出版では時間の安全弁が働いた後(8 step ごとの実行)だけに使う。手元 20 課題で成功・衝突は同等、jerk 中央 407 → 221。"""
        H = len(r); mu, eps = self.GV_MU, self.GV_EPS
        hist = getattr(self, "_gv_hist", [None, None])
        h2 = hist[0] if hist[0] is not None else (hist[1] if hist[1] is not None else r[0, :6])
        h1 = hist[1] if hist[1] is not None else r[0, :6]
        g = r[:, 6]; w = np.full(H, mu)
        prev_g = getattr(self, "_gv_last_g", None)
        prev_g = g[0] if prev_g is None else prev_g
        for t in range(H):
            gp = prev_g if t == 0 else g[t - 1]
            if np.sign(g[t]) != np.sign(gp):
                w[max(0, t - 5):t + 6] = mu * 100.0
        D = np.zeros((H, H)); c = np.zeros((H, 6))
        for t in range(H):
            D[t, t] = 1.0
            if t >= 1: D[t, t - 1] = -2.0
            if t >= 2: D[t, t - 2] = 1.0
        c[0] = 2 * h1 - h2; c[1] = -h1
        S = np.tril(np.ones((H, H)))
        A = D.T @ D + S.T @ np.diag(w) @ S
        v = np.linalg.solve(A, D.T @ c + S.T @ np.diag(w) @ S @ r[:, :6])
        dev = np.abs(np.cumsum(v - r[:, :6], axis=0)).max()
        if dev > eps:
            v = r[:, :6] + (v - r[:, :6]) * (eps / dev)
        out = r.copy(); out[:, :6] = v
        self._gv_last_g = g[-1]
        return out.astype(np.float32)

    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        # ハーネスは毎ステップここを呼ぶ。再計画の頻度はサーバ側で決める。
        # 1 回の推論で 8 ステップ分（NUM_ACTIONS_CHUNK）返るので、使い切るまで再推論しない。
        # 原典は「この値と揃えないと壊れる」と警告しているため、途中で打ち切らない。
        # ★ 10/10 R2: 毎 step 推論 + 重なった予測の平均化(ACT の temporal ensemble、重み exp(-0.01·i)、i=0 が最古)+ 回転 3 次元だけ EMA 0.5。
        #   全タスク共通・決定論的な後処理。手元 20 課題で成功・衝突は同等、jerk 中央 407 → 75。
        #   ★時間の安全弁: 最初の /reset から TE_BUDGET_SEC を過ぎたら、元の 8 step ごとの実行に戻す(Track 評価 1 時間の制限。課題によらず経過時間だけで決める)。
        #   安全弁の後は 8 step ごとの各チャンクを GROOVE 簡易版で滑らかにする(推論回数は元と同じ)。
        if self._te_on():
            a = self._te_action(obs)
        else:
            if self._chunk is None or self._idx >= len(self._chunk):
                self._chunk = self._groove(np.asarray(self._infer(obs), dtype=np.float32).reshape(-1, 7))
                self._idx = 0
            a = np.asarray(self._chunk[self._idx], dtype=np.float32).reshape(-1)[:7]
            self._idx += 1
        self._gv_hist = [self._gv_hist[1], a[:6].copy()]
        return a

    def reset(self, instruction: str = "", seed: int | None = None) -> None:
        # ★ 空文字が来たら前エピソードの指示文が残る。採点ハーネスは常に非空を渡すので
        #   実害は無いはずだが、静かに前のタスクを解こうとする形になるので必ず気付けるようにする。
        if instruction:
            self.instruction = instruction
        elif self.instruction:
            print("★ /reset の instruction が空。前の指示文を維持する", flush=True)   # 指示文そのものはログに出さない
        self._chunk = None
        self._idx = 0
        self._te_t, self._te_buf, self._te_rot = 0, [], None
        self._ph_lam, self._ph_since, self._ph_lastg = 0.0, 999, None
        self._gv_hist, self._gv_last_g = [None, None], None
        if seed is not None:
            import random
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            self.torch.manual_seed(seed)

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
