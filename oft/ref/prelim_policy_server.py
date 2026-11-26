#!/usr/bin/env python3
"""PARC2026 Track1 提出サーバ — OpenVLA-OFT+（7B）。

## 中身

```
model_weights/
  policy/            マージ済み本体（safetensors 4分割 + remote code）
  action_head--150000_checkpoint.pt
  proprio_projector--150000_checkpoint.pt
vendor/prismatic/    action head と proprio projector の実装
vendor/transformers/ 双方向注意を持つ fork（下記「同梱の理由」）
```

重みは `Sylvest/openvla-7b-oft-finetuned-libero-plus-mixdata` を出発点に、
π₀.₅ の成功ロールアウト（18,819 フレーム）を蒸留し、
**OFT 自身の成功ロールアウトを 5% の錨として混ぜた**もの（実 draw は 87/2000 = 4.3%）。

錨を入れる理由は、π₀.₅ の軌跡を一律に模倣させると
**OFT が既に勝っている領域まで π₀.₅ の水準に引き下がる**（上限が π₀.₅ になる）ため。
錨のロールアウトは評価セットと重複しないタスクで収集している。

★ 本体の教師（π₀.₅ 収集）はチャンク長 10、錨（OFT 収集）は 8 なので、
  サンプル抽出のストライドをソースごとに切り替えている。揃えると片方が
  「新しい観測を見て古い行動を答えろ」という壊れた教師になる。

学習の詳細は `oft/RECIPE.md`。

## 呼び出し規約

openvla-oft の `experiments/robot` から原典を取得して 1 項目ずつ照合した結果。
推測で埋めた箇所は無い。

| 項目 | 仕様 | 外したときの症状 |
|---|---|---|
| 画像の向き | 正面・手首とも 180 度回転（`libero_utils.py`） | 静かに精度が落ちる |
| 前処理 | JPEG 往復 → lanczos3 で 224 → **center_crop 0.9** | `run_libero_eval.py:138` が assert で必須化 |
| プロンプト | `In: What action should the robot take to {task}?\nOut:` | — |
| 2 枚目の入れ方 | `pixel_values` を **dim=1 で連結**（融合バックボーンは 1 枚 6ch） | — |
| 画像枚数 | `num_images_in_input = 2` を明示 | 既定 1 のままだと split で落ちる |
| proprio | `[eef_pos3, quat2axisangle(quat)3, gripper2]` を **q01/q99** で正規化 | `min/max` と取り違えると静かに劣化 |
| 行動 | `normalize_gripper_action(binarize)` → `invert_gripper_action` | **省くと掴む指令が一度も出ず 0%** |
| チャンク | 1 回の推論で 8 ステップ（`NUM_ACTIONS_CHUNK=8`） | — |

`quat2axisangle` は必須。`quat[:3]` を入れると正規化後に外れ値になる
（統計は axis-angle 側で作られており、平均が π 付近になる次元がある）。

## 同梱の理由

`vendor/transformers` は fork。PyPI の 4.40.1 には並列デコード用の双方向注意が無く、
56 個の行動トークンに因果マスクが掛かる。同一 6 タスクの実測で **28% → 71%** と別物になった。
**版番号は fork も 4.40.1 なので、版では入っているか判別できない。**
確認は `grep -c 'Moo Jin' vendor/transformers/models/llama/modeling_llama.py`。

採点環境は外部通信が遮断されるため `git+https://...` では入らない。だから同梱する。
この構成は transformers 5.x を要求する π₀.₅ 提出物とは**両立しない**（この zip は OFT 専用）。
"""
from __future__ import annotations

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


class BasePolicy(ABC):
    """ポリシーの基底クラス。get_action() と reset() を実装してください。"""

    @abstractmethod
    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        """観測からアクションを推論する。"""
        ...

    @abstractmethod
    def reset(self, instruction: str = "") -> None:
        """エピソード開始時に呼ばれる。内部状態をリセットしてください。"""
        ...


# ============================================================
# ここを編集する（MyPolicy の中身だけを自分のモデルに置き換える）
# ============================================================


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
        if self._chunk is None or self._idx >= len(self._chunk):
            self._chunk = self._infer(obs)
            self._idx = 0
        a = np.asarray(self._chunk[self._idx], dtype=np.float32).reshape(-1)[:7]
        self._idx += 1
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
    seed = None
    if body:
        import json
        data = json.loads(body)
        instruction = data.get("instruction", "")
        seed = data.get("seed")
    try:
        _policy.reset(instruction=instruction, seed=seed)
    except TypeError:      # seed を取らない実装との後方互換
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
