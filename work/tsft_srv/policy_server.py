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


def _prepare(a: np.ndarray, crop_scale: float = 0.9) -> Image.Image:
    """prepare_images_for_vla と同じ順序: リサイズ → PIL 化 → center crop。"""
    if a.shape[:2] != (IMG, IMG):
        a = _jpeg_roundtrip(a)
        a = np.asarray(Image.fromarray(a).convert("RGB").resize((IMG, IMG), Image.LANCZOS),
                       dtype=np.uint8)
    return Image.fromarray(_center_crop(a, crop_scale)).convert("RGB")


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
            trust_remote_code=True)
        self._merge_lora()   # ★10/21 評価用(work/tsft_srv): model_weights/lora があれば CPU で焼いてから MPS へ
        self.vla = self.vla.to(self.device).eval()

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
        if os.environ.get("PARC_GROOVE", "0") == "1":
            print(f"[後処理] GROOVE μ {os.environ.get('PARC_GV_MU', '1.0')} ε {os.environ.get('PARC_GV_EPS', '0.15')}"
                  f" endpin {os.environ.get('PARC_GV_ENDPIN', '-')}", flush=True)

        self.instruction = ""
        self._chunk = None
        self._idx = 0
        self._warmup()

    # ---- ★10/21 評価用: R1 の上に LoRA をメモリ上で焼く(空き 8GB で 15GB の焼き直しを置けないため) ----
    #   手順は bake_sub.sh(soup_from_adapters.py --a X --b X)と同じ: α/2 にしたアダプタを CPU の bf16 で 2 回 merge_and_unload。
    #   頭部は model_weights 直下(アダプタと一緒に学習したもの)をそのまま読む(soup の頭部は同じ 2 本の平均 = そのまま)。
    def _merge_lora(self) -> None:
        import json as _json
        import shutil
        import tempfile
        torch = self.torch
        d = _WEIGHTS / "lora"
        if not (d / "adapter_model.safetensors").exists():
            return
        from peft import PeftModel
        cfg = _json.loads((d / "adapter_config.json").read_text())
        cfg["lora_alpha"] = cfg["lora_alpha"] / 2.0
        half = Path(tempfile.mkdtemp(prefix="lora_half_"))
        (half / "adapter_config.json").write_text(_json.dumps(cfg))
        (half / "adapter_model.safetensors").symlink_to((d / "adapter_model.safetensors").resolve())
        probe = [n for n, _ in self.vla.named_parameters() if "q_proj.weight" in n][:3]
        snap = {n: p.detach().clone() for n, p in self.vla.named_parameters() if n in probe}
        for _ in range(2):
            self.vla = PeftModel.from_pretrained(self.vla, str(half), torch_dtype=torch.bfloat16).merge_and_unload()
        shutil.rmtree(half, ignore_errors=True)
        moved = max((self.vla.get_parameter(n).float() - snap[n].float()).abs().max().item() for n in probe)
        print(f"[合成] R1 に LoRA を焼き込み(メモリ上、α/2 × 2 = bake_sub.sh と同じ手順)・代表層の最大差 {moved:.3e}", flush=True)
        if moved == 0.0:
            raise RuntimeError("LoRA を焼いても重みが動いていない")

    # ---- 推論 ----
    def _infer(self, obs) -> np.ndarray:
        # ★10/12 TTA(PARC_TTA="0.9,0.86,0.94"): crop の大きさを変えた複数回の予測を平均(グリッパは平均してから二値化)。決定的な複数候補の一形態
        # ★10/13 前処理(全タスク共通・決定論的): PARC_IMG_TAVG=α 正面カメラ(固定)だけ前フレームと α 混合(ノイズ除去、手首は動くので混ぜない)、
        #   PARC_IMG_MED=k 両カメラに k×k のメディアンフィルタ
        ta = float(os.environ.get("PARC_IMG_TAVG", "0")); mk = int(os.environ.get("PARC_IMG_MED", "0"))
        if ta > 0 or mk > 0:
            obs = dict(obs)
            fr = np.asarray(obs["agentview_image"], dtype=np.float32)
            if ta > 0:
                pf = getattr(self, "_prev_front", None)
                cur = fr.copy()
                if pf is not None and pf.shape == fr.shape:
                    fr = (1 - ta) * fr + ta * pf
                self._prev_front = cur
            obs["agentview_image"] = np.clip(fr + 0.5, 0, 255).astype(np.uint8)
            if mk > 0:
                from PIL import ImageFilter
                for key in ("agentview_image", "robot0_eye_in_hand_image"):
                    obs[key] = np.asarray(Image.fromarray(np.asarray(obs[key], dtype=np.uint8)).filter(ImageFilter.MedianFilter(mk)))
        tta = os.environ.get("PARC_TTA", "")
        if tta and not getattr(self, "_in_tta", False):
            self._in_tta = True
            try:
                outs = [self._infer_ens(obs, float(c)) for c in tta.split(",")]
            finally:
                self._in_tta = False
            a = np.mean(outs, axis=0)
            if os.environ.get("PARC_TTA_LOG"):                               # ★10/14 TTA の各予測を記録(同じ瞬間の予測の揃い方 = 意図と揺れの見分けを調べる)
                self._tta_log = getattr(self, "_tta_log", []) + [np.stack(outs)]
                d = os.environ["PARC_TTA_LOG"]; os.makedirs(d, exist_ok=True)
                np.save(f"{d}/ep{getattr(self, '_tta_logn', 0) + 1:03d}.npy", np.stack(self._tta_log))
            a[..., -1] = np.sign(2.0 * a[..., -1] - 1.0); a[..., -1] *= -1.0
            return a
        a = self._infer_ens(obs, 0.9)
        a[..., -1] = np.sign(2.0 * a[..., -1] - 1.0)
        a[..., -1] *= -1.0
        return a

    def _ens_setup(self) -> None:
        """★10/13 2 モデルの予測アンサンブル: R1 の上に別レッグの LoRA を forward hook で足した予測と R1 の予測を平均する。"""
        import json as _json
        torch = self.torch
        self._lora_on = False
        self._ah_r1, self._pp_r1 = self.ah, self.pp
        self._ens_ok = False
        d = Path(os.environ["PARC_ENS_DIR"])
        if not (d / "adapter_model.safetensors").exists():
            print("[切り替え] l90 が無い → R1 だけで動く", flush=True); return
        from safetensors.torch import load_file
        cfg = _json.loads((d / "adapter_config.json").read_text())
        sc = float(cfg["lora_alpha"]) / float(cfg["r"])
        sd = load_file(str(d / "adapter_model.safetensors"))
        pairs = {}
        for k, v in sd.items():
            for tag in ("lora_A", "lora_B"):
                if f".{tag}." in k:
                    pairs.setdefault(k.replace("base_model.model.", "", 1).split(f".{tag}.")[0], {})[tag] = v
        mods = dict(self.vla.named_modules())
        miss = [n for n in pairs if n not in mods or not isinstance(mods[n], (torch.nn.Linear, torch.nn.Conv2d))]
        if miss or not pairs:
            print(f"★ [切り替え] LoRA の層が合わない {len(miss)}/{len(pairs)}(例 {miss[:2]})→ R1 だけで動く", flush=True); return
        pol = self
        for n, ab in pairs.items():
            A = ab["lora_A"].to(self.device, dtype=torch.bfloat16)
            B = (ab["lora_B"].float() * sc).to(self.device, dtype=torch.bfloat16)
            if isinstance(mods[n], torch.nn.Conv2d):   # 画像のパッチ埋め込み(peft の Conv2d LoRA: A = 同じ kernel/stride の畳み込み、B = 1×1)
                def _hook(mod, inp, out, A=A, B=B):
                    if not pol._lora_on:
                        return out
                    F = torch.nn.functional
                    h = F.conv2d(inp[0].to(A.dtype), A, stride=mod.stride, padding=mod.padding, dilation=mod.dilation)
                    return out + F.conv2d(h, B)
            else:
                def _hook(mod, inp, out, A=A, B=B):
                    if not pol._lora_on:
                        return out
                    return out + (inp[0].to(A.dtype) @ A.T) @ B.T
            mods[n].register_forward_hook(_hook)
        from prismatic.models.action_heads import L1RegressionActionHead
        from prismatic.models.projectors import ProprioProjector
        def _strip(sd):
            return {k.replace("module.", "", 1): v for k, v in sd.items()}
        llm_dim = getattr(self.vla, "llm_dim", None) or self.vla.config.text_config.hidden_size
        ah = L1RegressionActionHead(input_dim=llm_dim, hidden_dim=llm_dim, action_dim=7)
        ah.load_state_dict(_strip(torch.load(str(d / "action_head--150000_checkpoint.pt"), map_location="cpu", weights_only=False)))
        pp = ProprioProjector(llm_dim=llm_dim, proprio_dim=8)
        pp.load_state_dict(_strip(torch.load(str(d / "proprio_projector--150000_checkpoint.pt"), map_location="cpu", weights_only=False)))
        self._ah_ens = ah.to(torch.bfloat16).to(self.device).eval()
        self._pp_ens = pp.to(torch.bfloat16).to(self.device).eval()
        print(f"[アンサンブル] LoRA {len(pairs)} 層(scale {sc})・頭部 2 組", flush=True); self._ens_ok = True

    def _infer_ens(self, obs, crop: float) -> np.ndarray:
        if not os.environ.get("PARC_ENS_DIR"):
            return self._infer_raw(obs, crop)
        if not hasattr(self, "_ens_ok"):
            self._ens_setup()
        if not self._ens_ok:
            return self._infer_raw(obs, crop)
        a0 = self._infer_raw(obs, crop)
        self._lora_on = True; ah, pp = self.ah, self.pp; self.ah, self.pp = self._ah_ens, self._pp_ens
        try:
            a1 = self._infer_raw(obs, crop)
        finally:
            self._lora_on = False; self.ah, self.pp = ah, pp
        w = float(os.environ.get("PARC_ENS_W", "0.5"))
        # ★10/13 同じ瞬間の 2 モデルの食い違い(並進、チャンク平均)= 遅れを含まない迷いの量。GROOVE の強さの切り替えと記録に使う
        self._ens_dis = float(np.abs(a0[:, :3] - a1[:, :3]).mean())
        if os.environ.get("PARC_ENS_DLOG"):
            with open(os.environ["PARC_ENS_DLOG"], "a") as fh:
                fh.write(f"{self._ens_dis:.5f}\n")
        return (1 - w) * a0 + w * a1

    def _infer_raw(self, obs, crop: float) -> np.ndarray:
        torch = self.torch
        front = np.asarray(obs["agentview_image"], dtype=np.uint8)[::-1, ::-1]
        wrist = np.asarray(obs["robot0_eye_in_hand_image"], dtype=np.uint8)[::-1, ::-1]
        ims = [_prepare(front, crop), _prepare(wrist, crop)]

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
        # グリッパの規約変換(二値化して符号反転)は _infer 側。モデル出力 [0,1](1 が閉じる)→ robosuite [-1,1]
        return np.asarray(actions, dtype=np.float32).reshape(-1, 7)

    def _groove(self, r: np.ndarray) -> np.ndarray:
        """★ 10/10 GROOVE(arXiv 2609.13695)の簡易版: 新しいチャンクの腕 6 次元を、直前に送った 2 つの行動を境界条件にして
        Σ||2 階差分||² + μ Σ||累積のずれ||² を最小化(各次元独立の 8×8 連立方程式)。グリッパの開閉の前後 w step は μ を大きくしてずらさない。
        最後に累積のずれが ε を超えたら元へ引き戻す(比例縮小)。推論回数は変えない。"""
        H = len(r); mu = float(os.environ.get("PARC_GV_MU", "1.0")); eps = float(os.environ.get("PARC_GV_EPS", "0.15"))
        gate = os.environ.get("PARC_GV_GATE", "")                              # ★10/13 "lo,hi,mu_weak,eps_weak": 2 モデルが揃っていれば強く、食い違えば弱く滑らかに
        if gate and getattr(self, "_ens_dis", None) is not None:
            lo, hi, mw, ew = (float(x) for x in gate.split(","))
            gw = float(np.clip((self._ens_dis - lo) / max(hi - lo, 1e-9), 0, 1))
            mu = float(np.exp((1 - gw) * np.log(mu) + gw * np.log(mw))); eps = (1 - gw) * eps + gw * ew
        spd = os.environ.get("PARC_GV_SPD", "")                                # ★10/18 速さで強さを変える "lo,hi,mu_fast": チャンクの平均並進速さ ≤lo は mu のまま(細かい操作)、≥hi は mu_fast(空中の移動)、間は対数で補間
        if spd:
            lo, hi, mf = (float(x) for x in spd.split(","))
            sw = float(np.clip((np.linalg.norm(r[:, :3], axis=1).mean() - lo) / max(hi - lo, 1e-9), 0, 1))
            mu = float(np.exp((1 - sw) * np.log(mu) + sw * np.log(mf)))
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
        pin = float(os.environ.get("PARC_GV_ENDPIN", "0"))                     # ★10/17 終点固定: 8 step の合計移動(累積の最後)だけは元の計画に強く縛る。途中だけならし、遅れ(ずれ)をチャンクをまたいで持ち越さない
        if pin > 0:
            w[-1] = max(w[-1], pin)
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
        if os.environ.get("PARC_GV_ZDESC_RAW") == "1":                       # ★10/14 掴みに降りる間(グリッパ開・下向き)は z を平滑化しない(最後の降下が鈍って掴む位置が 3〜9mm 高くなった)
            m_ = (r[:, 6] < 0) & (r[:, 2] < 0)
            v[m_, 2] = r[m_, 2]
        if os.environ.get("PARC_GV_ROT_KEEP") == "1":                         # ★10/12 回転は GROOVE で動かさない(持った物の傾きが遅れてワインが当たった)
            v[:, 3:6] = r[:, 3:6]
        out = r.copy(); out[:, :6] = v
        self._gv_last_g = g[-1]
        return out.astype(np.float32)

    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        # ハーネスは毎ステップここを呼ぶ。再計画の頻度はサーバ側で決める。
        # 1 回の推論で 8 ステップ分（NUM_ACTIONS_CHUNK）返るので、使い切るまで再推論しない。
        # 原典は「この値と揃えないと壊れる」と警告しているため、途中で打ち切らない。
        # ★A/B 用ノブ(ローカル評価専用、提出 zip には入れない): PARC_EXEC_K step ごとに再推論(既定 8 = chunk 使い切り)
        # ★ 10/10 A/B: 重なった予測の平均化(ACT の temporal ensemble)。PARC_TE_K step ごとに推論し、
        #   今の step を予測している過去の全チャンクを exp(-m·i)(i=0 が一番古い予測)で重み付け平均。グリッパは平均の符号。PARC_ROT_EMA>0 なら回転 3 次元だけ EMA。
        te_k = int(os.environ.get("PARC_TE_K", "0"))
        if te_k > 0:
            if not hasattr(self, "_te_t"):
                self._te_t, self._te_buf, self._te_rot = 0, [], None
            t = self._te_t
            if t % te_k == 0:
                self._te_buf.append((t, np.asarray(self._infer(obs), dtype=np.float32).reshape(-1, 7)))
                if os.environ.get("PARC_TE_LOG"):                                  # ★10/11 予測の記録(sim なしで方式を比べるため)
                    self._te_log = getattr(self, "_te_log", []) + [self._te_buf[-1][1].copy()]
                    if len(self._te_log) % 20 == 0:                                 # 最後のエピソードは reset が来ないので途中でも書く
                        os.makedirs(os.environ["PARC_TE_LOG"], exist_ok=True)
                        np.save(f"{os.environ['PARC_TE_LOG']}/ep{getattr(self, '_te_logn', 0) + 1:03d}.npy", np.stack(self._te_log))
            self._te_buf = [(t0, c) for t0, c in self._te_buf if 0 <= t - t0 < len(c)]
            win = int(os.environ.get("PARC_TE_WIN", "0"))                     # ★10/11 新しい方から win 個だけ平均(遅れを減らす)
            preds = np.stack([c[t - t0] for t0, c in (self._te_buf[-win:] if win > 0 else self._te_buf)])           # 古い順
            w = np.exp(-float(os.environ.get("PARC_TE_M", "0.01")) * np.arange(len(preds)))
            # ★10/11 局面ゲート(PARC_TE_PHASE=1): 最新のチャンクの予測速度の谷(min/中央 < r0)か、3 step 以内にグリッパの切替があれば
            #   λ→1 で最新の予測へ連続に寄せる(重み × exp(−λ·m_new·age)、age は最新 0)。λ の変化は 1 step ±rate。PACE(2606.00537)の信号。
            if os.environ.get("PARC_TE_PHASE") == "1":
                newc = self._te_buf[-1][1]; v = np.linalg.norm(newc[:, :3], axis=1); rr = v.min() / (np.median(v) + 1e-6)
                gs = np.sign(newc[:, 6]); gsw = next((k for k in range(1, len(gs)) if gs[k] != gs[0]), 99)
                r0 = float(os.environ.get("PARC_PH_R0", "0.6534"))
                tgt = max(1.0 if gsw <= 3 else 0.0, float(np.clip((r0 - rr) / r0, 0, 1)))
                post = int(os.environ.get("PARC_PH_POST", "0"))               # ★10/11 開閉の直後 post step も最新に寄せる(掴んだ後の持ち上げの遅れ)
                if post > 0 and getattr(self, "_ph_since", 999) < post:
                    tgt = 1.0
                rate = float(os.environ.get("PARC_PH_RATE", "0.3")); lam = getattr(self, "_ph_lam", 0.0)
                lam = lam + float(np.clip(tgt - lam, -rate, rate)); self._ph_lam = lam
                w = w * np.exp(-lam * float(os.environ.get("PARC_PH_MNEW", "1.5")) * np.arange(len(preds))[::-1])
            a = (preds * w[:, None]).sum(0) / w.sum()
            kab = float(os.environ.get("PARC_TE_ABS", "0"))                   # ★10/14 遅れの無い平均化: 各チャンクの「計画した位置」を平均し、今の位置との差を κ だけ足す
            if kab > 0:                                                        #   (速度を平均すると遅れる。ACT の平均化は絶対位置の平均なので遅れない)。利得 G は実行した行動と実際の移動から逐次の最小二乗
                pe = np.asarray(obs["robot0_eef_pos"], dtype=np.float64).reshape(3)
                st = getattr(self, "_ab", None)
                if st is None:
                    st = self._ab = {"o": {}, "sxy": 0.0, "sxx": 0.0, "pp": None, "pa": None}
                if st["pp"] is not None:
                    st["sxy"] += float(np.dot(pe - st["pp"], st["pa"])); st["sxx"] += float(np.dot(st["pa"], st["pa"]))
                if t % te_k == 0:
                    st["o"][t] = pe.copy()
                st["o"] = {t0: o for t0, o in st["o"].items() if t - t0 < 8}
                G = st["sxy"] / st["sxx"] if st["sxx"] > 1.0 else 0.0
                if G > 1e-4:
                    bb = self._te_buf[-win:] if win > 0 else self._te_buf
                    tg = np.stack([st["o"][t0] + G * c[:t - t0 + 1, :3].sum(0) for t0, c in bb if t0 in st["o"]])
                    if len(tg) == len(preds):
                        T_ = (tg * w[:, None]).sum(0) / w.sum()
                        a[:3] = np.clip(a[:3] + kab * (T_ - (pe + G * a[:3])) / G, -1.0, 1.0)
                st["pp"] = pe
                st["pa"] = a[:3].astype(np.float64).copy()
            cfb = float(os.environ.get("PARC_TE_CF", "0"))                    # ★10/13 遅れ補償(相補フィルタ): a = TE + EMA_β(最新 − TE)。遅れ(低周波の偏り)だけ戻し揺れ(高周波)は捨てる
            if cfb > 0:
                d_ = preds[-1] - a
                self._cf_e = d_ if getattr(self, "_cf_e", None) is None else (1 - cfb) * self._cf_e + cfb * d_
                a = a + self._cf_e
            g = a[6]; a[6] = np.sign(g) if g != 0 else preds[-1, 6]
            if os.environ.get("PARC_TE_PHASE") == "1":                        # 送ったグリッパの切替からの step 数(PARC_PH_POST 用)
                lg_ = getattr(self, "_ph_lastg", None); ng_ = np.sign(preds[-1, 6]) if os.environ.get("PARC_TE_GNEW") == "1" else np.sign(a[6])
                self._ph_since = 0 if (lg_ is not None and ng_ != lg_) else getattr(self, "_ph_since", 999) + 1
                self._ph_lastg = ng_
            if os.environ.get("PARC_TE_RNEW") == "1":                         # ★10/11 回転は平均しない(最新の予測)。持った瓶の傾きの遅れで下端が隣の器をかすめた
                a[3:6] = preds[-1, 3:6]
            if os.environ.get("PARC_TE_ZUP") == "1":                          # ★10/11 上へは遅れない: z は平均と最新の大きい方(持ち上げの遅れで瓶の底が隣の器に当たった)
                a[2] = max(a[2], preds[-1, 2])
            if os.environ.get("PARC_TE_GNEW") == "1":                         # ★10/11 グリッパだけ最新の予測(平均化は開閉を中央 2 step 早めていた)
                a[6] = np.sign(preds[-1, 6]) if preds[-1, 6] != 0 else a[6]
            # ★ 10/10 夜 開閉ガード(PARC_TE_GG=w): 最新の予測のグリッパが直前に送った向きと違う(開閉しようとしている)か、
            #   開閉から w step 以内は、平均せず最新の予測をそのまま使う(平均の遅れで掴む位置が 9mm 高くなり掴み損ねた T2 の例から)
            gg = int(os.environ.get("PARC_TE_GG", "0"))
            if gg > 0:
                last = getattr(self, "_te_lastg", None); since = getattr(self, "_te_since", 999)
                if last is not None and np.sign(preds[-1, 6]) != last:
                    self._te_buf = self._te_buf[-1:]          # 開閉の前の計画は捨てる(再開時に古い予測へ引き戻されて跳ねないように)
                if (last is not None and np.sign(preds[-1, 6]) != last) or since < gg:
                    a = preds[-1].copy()
                newg = np.sign(a[6])
                self._te_since = 0 if (last is not None and newg != last) else since + 1
                self._te_lastg = newg
            al = float(os.environ.get("PARC_ROT_EMA", "0"))
            if al > 0:
                if self._te_rot is not None:
                    a[3:6] = al * a[3:6] + (1 - al) * self._te_rot
                self._te_rot = a[3:6].copy()
            self._te_t += 1
            s_ = float(os.environ.get("PARC_ACT_SCALE", "1.0"))               # ★10/11 平均化の経路にも並進の倍率
            if s_ != 1.0:
                a[:3] = np.clip(a[:3] * s_, -1.0, 1.0)
            return a.astype(np.float32)
        if self._chunk is None or self._idx >= min(len(self._chunk), int(os.environ.get("PARC_EXEC_K", "8"))):
            self._chunk = self._infer(obs)
            ss = os.environ.get("PARC_SPD_SCALE", "")                          # ★10/18 速い区間だけ加速 "lo,hi,scale": チャンクの平均並進速さ ≤lo は 1 倍、≥hi は scale 倍(並進のみ、±1 で切る)。衝突は遅い区間で起きる
            if ss:
                lo, hi, sc = (float(x) for x in ss.split(","))
                c_ = np.asarray(self._chunk, dtype=np.float32).reshape(-1, 7).copy()
                f_ = 1.0 + (sc - 1.0) * float(np.clip((np.linalg.norm(c_[:, :3], axis=1).mean() - lo) / max(hi - lo, 1e-9), 0, 1))
                c_[:, :3] = np.clip(c_[:, :3] * f_, -1.0, 1.0); self._chunk = c_
            if os.environ.get("PARC_GROOVE", "0") == "1":
                self._chunk = self._groove(np.asarray(self._chunk, dtype=np.float32).reshape(-1, 7))
            self._idx = 0
        a = np.asarray(self._chunk[self._idx], dtype=np.float32).reshape(-1)[:7]
        self._idx += 1
        ek = float(os.environ.get("PARC_K8_ROT_EMA", "0"))                    # ★10/13 8 step 実行の経路でも回転だけ EMA(平均化の回転 EMA の効きを切り分ける)
        if ek > 0:
            a = a.copy(); pr = getattr(self, "_k8_rot", None)
            if pr is not None:
                a[3:6] = ek * a[3:6] + (1 - ek) * pr
            self._k8_rot = a[3:6].copy()
        tau = float(os.environ.get("PARC_ROT_SOFT", "0"))                     # ★10/13 回転の小さな指令を縮める(soft threshold: r·max(0, 1−τ/|r|))。姿勢の経路長は正味の 3.5 倍
        if tau > 0:
            a = a.copy(); rn = float(np.linalg.norm(a[3:6]))
            a[3:6] = a[3:6] * (max(0.0, 1.0 - tau / rn) if rn > 0 else 0.0)
        J = float(os.environ.get("PARC_D2CLIP", "0"))                         # ★10/12 並進の 2 階差(≒ 手先 jerk)の山だけ削る
        h = getattr(self, "_gv_hist", [None, None])
        if J > 0 and h[0] is not None and h[1] is not None:
            a = a.copy(); base_ = 2 * h[1][:3] - h[0][:3]
            a[:3] = base_ + np.clip(a[:3] - base_, -J, J)
        self._gv_hist = (getattr(self, "_gv_hist", [None, None]) + [a[:6].copy()])[-2:]
        # ★A/B 用ノブ(ローカル評価専用、提出 zip には入れない): PARC_ACT_SCALE 並進 3 次元の倍率。
        #   既定 1.0 は何もしない(09/17 の基準とビット一致させるため乗算自体を飛ばす)。[-1,1] で clip。
        s = float(os.environ.get("PARC_ACT_SCALE", "1.0"))
        if s != 1.0:
            a = a.copy()
            a[:3] = np.clip(a[:3] * s, -1.0, 1.0)
        return a

    def reset(self, instruction: str = "", seed: int | None = None) -> None:
        if os.environ.get("PARC_TTA_LOG") and getattr(self, "_tta_log", None):
            self._tta_logn = getattr(self, "_tta_logn", 0) + 1; self._tta_log = []
        if os.environ.get("PARC_TE_LOG") and getattr(self, "_te_log", None):
            d = os.environ["PARC_TE_LOG"]; os.makedirs(d, exist_ok=True)
            self._te_logn = getattr(self, "_te_logn", 0) + 1
            np.save(f"{d}/ep{self._te_logn:03d}.npy", np.stack(self._te_log)); self._te_log = []
        # ★ 空文字が来たら前エピソードの指示文が残る。採点ハーネスは常に非空を渡すので
        #   実害は無いはずだが、静かに前のタスクを解こうとする形になるので必ず気付けるようにする。
        if instruction:
            self.instruction = instruction
        elif self.instruction:
            print(f"★ /reset の instruction が空。前の指示文を維持する: "
                  f"{self.instruction[:60]!r}", flush=True)
        self._chunk = None
        self._idx = 0
        self._te_t, self._te_buf, self._te_rot = 0, [], None
        self._gv_hist, self._gv_last_g = [None, None], None
        self._te_lastg, self._te_since = None, 999
        self._ph_lam, self._ph_since, self._ph_lastg = 0.0, 999, None
        self._k8_rot = None
        self._prev_front = None
        self._cf_e = None
        self._ab = None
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
