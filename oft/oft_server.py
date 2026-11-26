#!/usr/bin/env python3
"""OpenVLA-OFT+ を HTTP サーバとして立てる（oft/venv で実行）。

    oft/venv/bin/python oft/oft_server.py --port 8100

## なぜサーバに分けるのか

```
oft/venv     transformers 4.40.1 + OFT   ← robosuite/LIBERO は入っていない
本体の venv  LIBERO + robosuite + MuJoCo ← transformers 5.5.4（提出物と同じ）
```

**1 つの環境に同居させると衝突する。**提出物と同じく HTTP で分離する。

## OFT の推論規約（experiments/robot/ から写した）

- 画像は **agentview / wrist とも 180 度回転**して 224×224 にリサイズ
- プロンプトは `In: What action should the robot take to {task}?\nOut:`
- 手首画像は `pixel_values` を **dim=1 で連結**して渡す
- **state = [eef_pos(3), quat2axisangle(quat)(3), gripper_qpos(2)]**
  ★ π₀.₅ は `quat[:3]` を使う。**ここが違う。**間違えると静かに壊れる
- 行動ヘッド（L1 回帰）と固有受容射影は本体と別ファイルで、
  **`module.` 接頭辞付き**（DDP 学習の名残）。剥がして読む
- `unnorm_key` はタスクの suite（libero_10 / libero_goal / …）
- 1 回の推論で **8 ステップ分**の行動チャンクが返る（NUM_ACTIONS_CHUNK=8）
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np
import torch
from PIL import Image

R = Path(__file__).resolve().parent
# 重みの場所。手元は oft/model、A100 は ~/oft_model なので環境変数で差し替える。
MODEL = os.environ.get("PARC_OFT_MODEL", str(R / "model"))
IMG = 224

_STATE: dict = {}
# 正規化方式は prismatic の定数が持つ。決め打ちせず読み出す。
_NORM_Q99 = True  # load() で実際の定数から上書きする
ACT_SCALE = float(os.environ.get("PARC_ACT_SCALE", "1.0"))


def quat2axisangle(quat):
    """robosuite の実装をそのまま（OFT の libero_utils.py が使っているもの）。"""
    q = np.array(quat, dtype=np.float64).copy()
    q[3] = min(1.0, max(-1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (q[:3] * 2.0 * math.acos(q[3])) / den


def load():
    from transformers import AutoModelForVision2Seq, AutoProcessor
    from prismatic.models.action_heads import L1RegressionActionHead
    from prismatic.models.projectors import ProprioProjector

    # ★ CUDA を先に見る。Mac 用に mps だけ見ていたため A100 で cpu に落ち、
    #   GPU 使用 662MiB・15GB が乗らないまま激遅で回っていた（実際に踏んだ）。
    if torch.cuda.is_available():
        dev = "cuda"
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        dev = "mps"
    else:
        dev = "cpu"
    print(f"device={dev} / 本体を読み込み中（15GB）…", flush=True)
    proc = AutoProcessor.from_pretrained(MODEL, trust_remote_code=True)
    vla = AutoModelForVision2Seq.from_pretrained(
        MODEL, torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
        trust_remote_code=True).to(dev).eval()
    llm_dim = vla.llm_dim if hasattr(vla, "llm_dim") else vla.config.text_config.hidden_size

    # ★ 融合バックボーン（SigLIP+DINOv2）は 1 枚を 6ch で扱う。正面+手首の 2 枚を渡すので
    #   12ch になるが、既定の num_images_in_input=1 だと [3,3] に割ろうとして落ちる。
    #   OFT 本体も experiments/robot 側でここを明示設定している。
    vla.vision_backbone.num_images_in_input = 2
    print(f"num_images_in_input = {vla.vision_backbone.num_images_in_input}", flush=True)

    global _NORM_Q99
    from prismatic.vla.constants import ACTION_PROPRIO_NORMALIZATION_TYPE, NormalizationType
    _NORM_Q99 = ACTION_PROPRIO_NORMALIZATION_TYPE == NormalizationType.BOUNDS_Q99
    print(f"proprio 正規化 = {'q01/q99' if _NORM_Q99 else 'min/max'}", flush=True)
    print(f"步幅の倍率 ACT_SCALE = {ACT_SCALE}", flush=True)

    def _strip(sd):
        # DDP 学習の名残で `module.` が付いている
        return {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}

    ah = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7)
    ah.load_state_dict(_strip(torch.load(f"{MODEL}/action_head--150000_checkpoint.pt",
                                         map_location="cpu", weights_only=False)))
    ah = ah.to(torch.bfloat16).to(dev).eval()

    pp = ProprioProjector(llm_dim=llm_dim, proprio_dim=8)
    pp.load_state_dict(_strip(torch.load(f"{MODEL}/proprio_projector--150000_checkpoint.pt",
                                         map_location="cpu", weights_only=False)))
    pp = pp.to(torch.bfloat16).to(dev).eval()
    print("行動ヘッド・固有受容射影とも読み込み完了", flush=True)
    return proc, vla, ah, pp, dev


def _jpeg_roundtrip(a: np.ndarray) -> np.ndarray:
    """`resize_image_for_policy` 前段の JPEG 往復。

    原典は `tf.image.encode_jpeg` → `decode_image`。「RLDS の学習パイプラインと
    同じ方式にして分布を合わせる」ためのもので、画質を上げる処理ではない。
    TF の既定は quality=95 / chroma_downsampling=True（4:2:0）なので PIL で揃える。
    """
    buf = io.BytesIO()
    Image.fromarray(a).convert("RGB").save(buf, format="JPEG", quality=95, subsampling=2)
    buf.seek(0)
    return np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)


def _center_crop(a: np.ndarray, crop_scale: float = 0.9) -> np.ndarray:
    """`center_crop_image`（crop_scale 0.9）を numpy で厳密に再現する。

    ★ これは任意の飾りではない。原典 run_libero_eval.py:138 が
      `assert cfg.center_crop` で**必須**にしている
      （モデルが画像オーグメント付きで学習されているため）。省くと視野が広すぎて分布が外れる。

    `tf.image.crop_and_resize` は正規化座標＋バイリニアで、
    出力画素 i は `y1*(H-1) + i*(y2-y1)*(H-1)/(out-1)` に対応する（align_corners 相当）。
    PIL の box 付き resize は面積ベースで規約が違うので、ここは自前で引く。
    """
    h, w = a.shape[:2]
    f = math.sqrt(crop_scale)
    lo = (1.0 - f) / 2.0
    hi = lo + f
    out = IMG
    ys = lo * (h - 1) + np.arange(out) * (hi - lo) * (h - 1) / (out - 1)
    xs = lo * (w - 1) + np.arange(out) * (hi - lo) * (w - 1) / (out - 1)
    y0 = np.floor(ys).astype(np.int32); y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.floor(xs).astype(np.int32); x1 = np.clip(x0 + 1, 0, w - 1)
    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]
    p = a.astype(np.float32)
    top = p[y0][:, x0] * (1 - wx) + p[y0][:, x1] * wx
    bot = p[y1][:, x0] * (1 - wx) + p[y1][:, x1] * wx
    return np.clip(np.round(top * (1 - wy) + bot * wy), 0, 255).astype(np.uint8)


def _prepare(a: np.ndarray) -> Image.Image:
    """原典 `prepare_images_for_vla` と同じ順序: リサイズ → PIL 化 → center crop。"""
    if a.shape[:2] != (IMG, IMG):
        a = _jpeg_roundtrip(a)
        im = Image.fromarray(a).convert("RGB").resize((IMG, IMG), Image.LANCZOS)
        a = np.asarray(im, dtype=np.uint8)
    return Image.fromarray(_center_crop(a)).convert("RGB")


def act(obs: dict) -> list[list[float]]:
    proc, vla, ah, pp, dev = _STATE["m"]
    # ★ 180 度回転は OFT の libero_utils.py と同じ。抜くと全タスク 0 になる
    front = np.asarray(obs["agentview"], dtype=np.uint8)[::-1, ::-1]
    wrist = np.asarray(obs["wrist"], dtype=np.uint8)[::-1, ::-1]
    ims = [_prepare(a) for a in (front, wrist)]
    prompt = f"In: What action should the robot take to {obs['task'].lower()}?\nOut:"
    inputs = proc(prompt, ims[0]).to(dev, dtype=torch.bfloat16)
    w = proc(prompt, ims[1]).to(dev, dtype=torch.bfloat16)
    inputs["pixel_values"] = torch.cat([inputs["pixel_values"], w["pixel_values"]], dim=1)

    st = np.asarray(obs["state"], dtype=np.float64)      # [pos3, quat4, grip2] を受け取る
    proprio = np.concatenate([st[:3], quat2axisangle(st[3:7]), st[7:9]])
    # ★ 正規化の基準は ACTION_PROPRIO_NORMALIZATION_TYPE で決まる。
    #   この重みは BOUNDS_Q99 なので **q01/q99** を使う（min/max ではない）。
    #   定数名のとおり action と proprio の**両方**に掛かる規約で、
    #   min/max を使うとレンジが最大 1.96 倍広く、状態が 0 側に潰れる
    #   （幅 2 の空間で平均 0.065・最大 0.127 のズレ。実測して確認した）。
    # ★ 09/30(点検): 統計の鍵はこの重みでは libero_10 / goal / object / spatial の 4 つだけ(中身は同一)。LIBERO-90 の物差し(l90b)は
    #   suite が libero_90x で鍵が無く、KeyError → 評価側(collect_dpo)が 1 本目で落ちて l90b が毎回空振りになるところだった
    #   (Mac の l90r は提出物のサーバ = 常に libero_10 で測っていたので出なかった)。無い鍵は提出物と同じ libero_10 に読み替える
    key = obs.get("unnorm_key") or "libero_10"
    if key not in vla.norm_stats:
        if key not in _STATE.setdefault("unnorm_fallback", set()):
            _STATE["unnorm_fallback"].add(key)
            print(f"unnorm_key {key} は統計に無い → libero_10 を使う(提出物のサーバと同じ)", flush=True)
        key = "libero_10"
    ns = vla.norm_stats[key]["proprio"]
    if _NORM_Q99:
        lo, hi = np.array(ns["q01"]), np.array(ns["q99"])
    else:
        lo, hi = np.array(ns["min"]), np.array(ns["max"])
    proprio = np.clip(2 * (proprio - lo) / (hi - lo + 1e-8) - 1, -1, 1)

    with torch.inference_mode():
        actions, _ = vla.predict_action(
            **inputs, unnorm_key=key, do_sample=False,
            proprio=proprio, proprio_projector=pp, action_head=ah)
    a = np.asarray(actions, dtype=np.float32).reshape(-1, 7)

    # ★ 步幅の倍率（PARC_ACT_SCALE）。既定 1.0 で無効。
    # OFT の失敗は 57% が 300 步の時間切れで、衝突や破綻ではない。
    # 行動statisticsを見ると 1 步あたりの動きが π₀.₅ より小さく、しかも飽和していない:
    #   並進|a| 平均  OFT 0.180 / π₀.₅ 0.260   最大 OFT 0.945（上限 1.0 に余裕）
    # つまり「慎重すぎて間に合わない」。0.260/0.180 ≒ 1.44 が同ペースになる倍率。
    # ★ 並進だけを速めると並進/回転の比が変わって軌道の形が崩れるので、
    #   運動 6 次元を等倍する（「同じ経路を速く」に近い）。グリッパは二値なので触らない。
    if ACT_SCALE != 1.0:
        a[..., :6] = np.clip(a[..., :6] * ACT_SCALE, -1.0, 1.0)

    # ★ グリッパの後処理。OFT の experiments/robot/robot_utils.py と同じ。
    #   モデルは [0,1] で開閉を出すが、robosuite は [-1,1] で **符号が逆**（-1 が閉じる）。
    #   ここを省くと「掴む指令が一度も出ない」まま押し回すだけになり、
    #   衝突ばかりで 0% になる（前回そのまま踏んだ）。
    #     normalize_gripper_action(binarize=True): 2x-1 したうえで sign を取る
    #     invert_gripper_action:                   符号を反転
    a[..., -1] = np.sign(2.0 * a[..., -1] - 1.0)
    a[..., -1] *= -1.0
    return a.tolist()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):     # アクセスログを抑制
        pass

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(n) or b"{}")
        try:
            out = {"actions": act(body)}
            code = 200
        except Exception as e:                                    # noqa: BLE001
            import traceback
            out = {"error": f"{type(e).__name__}: {e}",
                   "trace": traceback.format_exc()[-1200:]}
            code = 500
            print(out["trace"], flush=True)
        b = json.dumps(out).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8100)
    a = p.parse_args()
    _STATE["m"] = load()
    print(f"OFT サーバ起動 :{a.port}", flush=True)
    HTTPServer(("127.0.0.1", a.port), H).serve_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
