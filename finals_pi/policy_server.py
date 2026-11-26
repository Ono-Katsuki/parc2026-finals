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

# ★ 予選の π₀.₅ 提出実装を移植（lerobot は vendor/ に同梱）。

import argparse
import os
from abc import ABC, abstractmethod
from pathlib import Path

# --- lerobot / transformers を import する前に環境を固定する ------------------
# 採点環境は外部通信を遮断するため、Hub アクセスが発生すると起動に失敗する。
_HERE = Path(__file__).resolve().parent
# 採点環境は Python 3.10 で lerobot 0.6.0 を pip install できない（Requires-Python >=3.12）。
# PEP 695 の型構文などを 3.10 等価表現に直したものを vendor/ に同梱している（vendor_lerobot.py）。
import sys  # noqa: E402
import time  # noqa: E402
_VENDOR = _HERE / "vendor"
if _VENDOR.is_dir():
    sys.path.insert(0, str(_VENDOR))
_WEIGHTS = _HERE / "model_weights"
os.environ.setdefault("HF_HUB_CACHE", str(_WEIGHTS / "hf_cache"))
os.environ.setdefault("HF_HOME", str(_WEIGHTS / "hf_cache"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
# torch.compile の max-autotune は L4 で 600 秒経っても終わらず、起動制限に当たる。
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")

import msgpack  # noqa: E402
import numpy as np  # noqa: E402
import uvicorn  # noqa: E402
from fastapi import FastAPI, Request, Response  # noqa: E402


# ============================================================
# ポリシーのインターフェース定義（変更不可）
# ============================================================


POLICY_DIR = _WEIGHTS / "policy"

# 1 回の推論で消費する action 数。chunk を伸ばしてもリクエスト数は減らない
# （配布パイプラインは毎ステップ POST する）ので、減るのは推論回数だけ。
# SmolVLA 論文 Table 13 で n_action_steps を伸ばすと成功率が落ちるため、
# config 既定の 50 ではなく 10 を使う。
N_ACTION_STEPS = 10

# --- 後処理（滑らかさ・衝突対策）------------------------------------------
# Total Score = success × (1 − collision) × smooth metrics であり、
# smooth metrics は time / jerk / SPARC / trajectory / rotation の重み付き和。
# つまり成功率だけ上げても伸びない。以下は全タスク共通の決定論的な整形で、
# 大会の規則の範囲に収まる。
#
# 既定は全て無効（0）で、環境変数を立てたときだけ効く。A/B 用。
#   PARC_EMA   : 指数移動平均の係数 α。a = α·a_raw + (1−α)·a_prev
#   PARC_SLEW  : 1 ステップあたりの変化量の上限（絶対値）
#   PARC_BLEND : チャンク切り替え時に前チャンクへ線形ブレンドするステップ数
# グリッパ（第 7 次元）は二値的な指令なので平滑化しない。鈍らせると掴めない。
SMOOTH_EMA = float(os.environ.get("PARC_EMA", "0"))
SMOOTH_SLEW = float(os.environ.get("PARC_SLEW", "0"))
# ★ 11/05 PARC_TE=W(>0)で毎 step 推論 + 平均化(各チャンクの先頭 W 手)。既定 0 = 今までどおり 8 手ずつ。採否は memG と LB の後で
TE_WINDOW = int(os.environ.get("PARC_TE", "0"))
TE_ROT_EMA = float(os.environ.get("PARC_TE_ROT", "0.5"))
TE_BUDGET_SEC = float(os.environ.get("PARC_TE_BUDGET", str(45 * 60)))   # ★ Track 評価 1 時間の安全弁: 最初の /reset からこれを過ぎたら 10 手ずつの実行に戻す(経過時間だけで決める)
CHUNK_BLEND = int(os.environ.get("PARC_BLEND", "0"))
# ★ 11/10 PARC_SPD=s(既定 1 = 何もしない)。腕の 6 次元(並進・回転の変位指令)を全 step 一律に s 倍する。グリッパは触らない。
#   速度上限・平滑化・移動量の制限の型(全タスク共通・決定論的、観測も課題も見ない)。採点の time 項と jerk 項の釣り合いを LB で測るため
SPD_SCALE = float(os.environ.get("PARC_SPD", "1"))
# ★ 11/10 夕 PARC_SPDR=回転 3 次元だけの倍率(既定は PARC_SPD と同じ)。回転の経路長・回転 jerk だけを動かす確認用。
SPD_ROT = float(os.environ.get("PARC_SPDR", "") or SPD_SCALE)

# --- 画像の劣化対策（Sensor Noise 用）-------------------------------------
# 実測で Sensor Noise が 27.5% と最弱だった（他は 47〜78%）。
# タスク名の _noise_N に応じて環境側が motion/gaussian/zoom blur・fog・glass blur を
# 掛けてくる。ぼけた画像で π₀.₅ が機能していない。
#
# ここでは「ぼけ具合を推定して、ぼけているときだけ鮮鋭化する」。
# 無劣化の入力にまで掛けると他カテゴリを落とすので、必ず判定を挟む。
#   PARC_DENOISE : 鮮鋭化の強さ（0 で無効）。unsharp mask の量
#   PARC_DN_TH   : 発動する閾値。ラプラシアン分散がこれ未満なら「ぼけている」
DENOISE = float(os.environ.get("PARC_DENOISE", "0"))
DENOISE_TH = float(os.environ.get("PARC_DN_TH", "60"))
# 閾値を決めるための計測モード。1 にすると鮮鋭度を毎フレーム標準出力に流す。
DN_LOG = os.environ.get("PARC_DN_LOG", "") == "1"

# --- 固定初期ノイズ（Golden Ticket）------------------------------------------
# π₀.₅ は flow matching なので、推論ごとに N(0,1) からノイズを引く。
# 同じ観測でも引いたノイズ次第で行動が変わり、これが「4 回中 1〜2 回落とす」
# 揺れの一因になる。ノイズを毎回引かず「探索で見つけた 1 本の定数」に固定すると
# 下流性能が上がる、という報告がある（凍結したポリシーのまま、学習は不要）。
#
#   PARC_GOLDEN=<整数>  … その seed から作った定数ノイズを毎回使う
#   未設定              … 従来どおり毎回サンプリング
# 重みは一切触らないので、独自学習要件はこれとは別に満たす必要がある。
GOLDEN = os.environ.get("PARC_GOLDEN", "")
# --- denoise ステップ数 -------------------------------------------------------
# modeling_pi05.py:805 の num_steps。dt = -1/num_steps で flow ODE を Euler 積分する。
# 既定 10。増やせば軌道の解が精しくなるが推論時間が線形に伸びる。
# 後処理と違って「出力を後から均す」のではなく「解き方」を変えるので、
# これまで全滅した 7 条件とは効き方の系統が違う。
#   PARC_STEPS=<整数>  … その値を使う / 未設定 … config のまま
STEPS = os.environ.get("PARC_STEPS", "")
# --- Real-Time Chunking（チャンク境界の連続性）--------------------------------
# 50 チャンクのうち先頭 10 個だけ使って再推論するので、境界に不連続が生じる。
# RTC は新チャンクの先頭を「前チャンクの未実行分」に一致させるよう
# denoise の各段で勾配補正をかける（inpainting として解く）。
# lerobot 側は実装済み（policies/rtc/）。呼び出し規約だけこちらで書く。
#
#   PARC_RTC=1  … 有効化（execution_horizon = n_action_steps）
#   未設定      … 従来どおり
# 注意: prev_chunk_left_over は「正規化済み・32 次元パディング済み」の空間で渡す。
# サーバが持っている self._chunk は unpad かつ逆正規化済みなので、そのまま渡すと
# 尺度が違ったまま静かに誤った補正がかかる。model.sample_actions の生出力を掴む。
RTC_ON = os.environ.get("PARC_RTC", "") == "1"
# --- 推論精度 ---------------------------------------------------------------
# 配布重みは F32 122 個 / BF16 690 個の混在。既定はその精度のまま推論する。
# bf16 → fp32 に上げても重みの情報は増えないが、計算の途中経過の丸めが減る。
# 効きうるのは flow ODE の Euler 積分（modeling_pi05.py:835 の
# x_t = x_t + dt * v_t を 10 回）で、bf16 だと毎回の丸めが蓄積する。
#   PARC_FP32=1 … 重みを float32 に変換して推論（zip は bf16 のままでよい）
FP32 = os.environ.get("PARC_FP32", "") == "1"
# 画像キーの割り当て修正。
# ★ 2026-09-12: 既定を ON にする。採点環境は環境変数を渡さない(nobody + 専用 venv で起動)ので、
#   既定 OFF のままだと正面がダミー枠・手首が主カメラ枠に入り、T3 の学習済みモデル(image=正面で学習)が
#   採点で 0.000 になった(手元は PARC_IMGFIX=1 で 42/100)。無効化したいときだけ PARC_IMGFIX=0 を明示する。
IMG_FIX = os.environ.get("PARC_IMGFIX", "1") == "1"

# --- 劣化を検出したときだけ配線を直す（PARC_AUTOFIX）--------------------------
# imgfix（正面と手首を正しい位置に入れる）は **Sensor Noise を大きく動かす**。
# ローカル 70 タスク評価（各 4 エピソード）での実測:
#
#   Sensor Noise   現行 20% → 修正 75%   （Fisher p=0.0012）
#   クリーン       現行 60% → 修正 59%   （差は 1pt、実質なし）
#
# ★ 現行の 20% は **本番実測 22.5% と一致する**。修正後の 75% は公開モデル各社の
#   74〜89% と同水準。つまり「Sensor Noise だけ壊滅している」のはモデルの弱さではなく
#   この配線ミスだった。劣化は agentview_image にのみ掛かるので、現行配線は
#   ノイズ画像をモデルの主カメラ枠に、手首画像を副枠に入れていたことになる。
#
# GCP で観測した Camera/Objects −10pt はローカルでは再現しなかったが、
# AUTOFIX なら clean 側で現行配線を保つのでその論点自体が消える。
#
# 劣化は `agentview_image`（正面）にのみ掛かる。**劣化しているときだけ**配線を直せば、
# 損失側（clean タスクでの Camera/Objects）を避けて利得だけ取れる。
#
# 判定は **入力画像そのものの鮮鋭度**（`_sharpness`）で行う。task_id は読まない
# ——評価条件をメタデータから検出するのは規約上も印象上も避ける。
# 規則は全タスク共通で、入力だけが挙動を決める。
#
# 収集済み 1,632 本での実測（`_sharpness` と同一式）:
#   劣化あり  中央値   60.3 / 95% 点 250
#   クリーン  中央値 1650.3 / 5%  点 633
#   閾値 400 → 劣化を 99% 検出 / クリーンの誤検出 2%
#
# **エピソード単位で 1 回決めて固定する。**フレームごとに切り替えると
# 時間的な一貫性が壊れ、チャンクの継ぎ目で挙動が飛ぶ。
# ★ 既定で有効。採点環境は環境変数を渡さないので、ここが "0" だと提出物では死ぬ。
#   無効化したいときだけ PARC_AUTOFIX=0 を明示する。
AUTOFIX = os.environ.get("PARC_AUTOFIX", "1") != "0"
AUTOFIX_TH = float(os.environ.get("PARC_AUTOFIX_TH", "400"))
# 180 度回転をカメラごとに切り替える。既定 "0,1" は両方回す（従来どおり）。
# 「回転が必要」と判定した過去の A/B は現行の割り当てのまま行ったので、
# 実際に検証されたのは「手首画像を image 枠に入れるときは回転が要る」ことだけ。
# 正面画像に同じ回転が要るとは限らないため、独立に振れるようにする。
#   PARC_ROT=0,1 … 両方回す / =0 … 1 枚目だけ / =1 … 2 枚目だけ / = … 回さない
ROT_IDX = {int(x) for x in os.environ.get("PARC_ROT", "0,1").split(",") if x.strip().isdigit()}


def _sharpness(img_u8: np.ndarray) -> float:
    """ラプラシアン分散でぼけ具合を測る。値が小さいほどぼけている。"""
    g = img_u8[..., 0] * 0.299 + img_u8[..., 1] * 0.587 + img_u8[..., 2] * 0.114
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1])
    return float(lap.var())


def _unsharp(img_u8: np.ndarray, amount: float) -> np.ndarray:
    """3x3 平均でぼかした像との差を足し戻す（unsharp mask）。依存を増やさない実装。"""
    x = img_u8.astype(np.float32)
    pad = np.pad(x, ((1, 1), (1, 1), (0, 0)), mode="edge")
    blur = np.zeros_like(x)
    for dy in (0, 1, 2):
        for dx in (0, 1, 2):
            blur += pad[dy:dy + x.shape[0], dx:dx + x.shape[1]]
    blur /= 9.0
    return np.clip(x + amount * (x - blur), 0, 255).astype(np.uint8)


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """(x, y, z, w) の四元数を axis-angle (3,) に変換する。

    robosuite.utils.transform_utils.quat2axisangle と同じ規約。
    LIBERO 系 VLA の学習時の state はこの形式で作られている。
    """
    q = np.asarray(quat, dtype=np.float64)
    w = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - w * w)
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * np.arccos(w) / den).astype(np.float32)


def build_state(obs: dict[str, np.ndarray]) -> np.ndarray:
    """LIBERO 標準の 8 次元 state を組む。

    obs は eef_quat を 4 次元で返すので axis-angle へ変換する必要がある。
    """
    return np.concatenate(
        [
            np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3),
            quat2axisangle(obs["robot0_eef_quat"]),
            np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2),
        ]
    ).astype(np.float32)


def _resolve_feature_keys(cfg, fix: bool = False) -> tuple[list[str], str]:
    """config.input_features から画像キーと state キーを取り出す。

    `fix=True` は PARC_IMGFIX と同じ効果を、その呼び出しに限って与える
    （PARC_AUTOFIX が劣化を検出したときに使う）。

    キー名をハードコードせず宣言側から引くことで、チェックポイントを差し替えても
    そのまま動く。主カメラが先、手首カメラが後になるように並べる。
    """
    feats = getattr(cfg, "input_features", None) or {}
    img_keys, state_key = [], None
    for k in feats:
        low = k.lower()
        # empty_camera_N は config.empty_cameras によるダミー枠で、実カメラではない。
        # 既定（PARC_IMGFIX=0）では従来どおり含める。含めるとアルファベット順で
        # 先頭に来るため、正面画像が空枠に入り手首画像が image に入る割り当てになる。
        # PARC_IMGFIX=1 で除外し、image=正面 / image2=手首 の正しい対応にする。
        if (IMG_FIX or fix) and "empty" in low:
            continue
        if "image" in low or "images" in low or "pixels" in low:
            img_keys.append(k)
        elif "state" in low:
            state_key = k
    img_keys.sort(key=lambda k: ("wrist" in k.lower() or "hand" in k.lower(), k))
    if state_key is None:
        state_key = "observation.state"
    return img_keys, state_key


class MyPolicy(BasePolicy):
    """π₀.₅（PaliGemma 3B + action expert）を LIBERO 摂動環境で動かす。"""

    def __init__(self) -> None:
        import torch

        self.torch = torch
        # 採点環境は CUDA だが、手元の Mac で本番と同じ経路を検証するため MPS も見る。
        # CUDA 機では従来どおり "cuda" になるので採点時の挙動は変わらない。
        if torch.cuda.is_available():
            self.device = "cuda"
        elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            self.device = "mps"
        else:
            self.device = "cpu"

        policy = self._load()
        policy.eval()
        self.policy = policy
        self.cfg = policy.config

        self.n_action_steps = N_ACTION_STEPS
        self._te_t_first = None   # 平均化の安全弁はウォームアップの後、最初の評価から数える
        self.img_keys, self.state_key = _resolve_feature_keys(self.cfg)
        # PARC_AUTOFIX 用に「直した並び」も先に作っておく（毎回組み直さない）
        self.img_keys_fixed, _ = _resolve_feature_keys(self.cfg, fix=True)
        # エピソードごとに 1 回だけ決めて固定する。None = 未判定
        self._autofix_on: bool | None = None
        self.pre, self.post = self._make_processors()

        if STEPS != "":
            old = getattr(self.cfg, "num_inference_steps", None)
            if old is None:
                # 効いていることを示せないなら止める（歯止め 2）。
                raise SystemExit("★ config に num_inference_steps が無い。PARC_STEPS は使えない")
            self.cfg.num_inference_steps = int(STEPS)
            print(f"[STEPS] denoise ステップ数 {old} → {self.cfg.num_inference_steps}", flush=True)

        self._raw_chunk = None
        if RTC_ON:
            self._install_rtc()

        self._golden = None
        if GOLDEN != "":
            self._install_golden_noise(int(GOLDEN))

        self._chunk: np.ndarray | None = None
        self._idx = 0
        self._prev_action: np.ndarray | None = None
        self._blend_from: np.ndarray | None = None
        self._blend_left = 0
        self.instruction = ""

        # ウォームアップは必須。cold の 1 発目は warm の 300 倍かかり、
        # 10 秒制限を単独で超える。
        self._warmup()


    def _install_rtc(self) -> None:
        """RTC を有効化し、生チャンクを掴むフックを入れる。

        効いていることを示すログを出し、確認できなければ起動を止める。
        「サーバは動き、完走し、それらしい数字を返す」型の事故を防ぐため。
        """
        from lerobot.policies.rtc.configuration_rtc import RTCConfig

        self.cfg.rtc_config = RTCConfig(enabled=True,
                                        execution_horizon=self.n_action_steps)
        self.policy.init_rtc_processor()
        if not self.policy._rtc_enabled():  # noqa: SLF001
            raise SystemExit("★ RTC を有効化できなかった")
        if getattr(self.policy.model, "rtc_processor", None) is None:
            raise SystemExit("★ model に rtc_processor が渡っていない")

        # sample_actions の生出力（正規化済み・パディング済み）を保存する。
        model = self.policy.model
        orig = model.sample_actions

        def wrapped(*a, **kw):
            out = orig(*a, **kw)
            self._raw_chunk = out.detach()
            return out

        model.sample_actions = wrapped
        print(f"[RTC] 有効  execution_horizon={self.n_action_steps} / "
              f"schedule={self.cfg.rtc_config.prefix_attention_schedule} / "
              f"max_guidance_weight={self.cfg.rtc_config.max_guidance_weight}", flush=True)

    def _install_golden_noise(self, seed: int) -> None:
        """sample_noise を「毎回同じ定数」を返すものに差し替える。

        seed からノイズを 1 本だけ作って保持し、以降その参照を返す。
        形状は (1, chunk_size, max_action_dim)。バッチ形状が変わった場合や
        まだ作っていない場合は、その形状ぶんを同じ seed から作り直す。
        """
        torch = self.torch
        model = getattr(self.policy, "model", None)
        if model is None or not hasattr(model, "sample_noise"):
            print("[GOLDEN] sample_noise が見つからないので無効化", flush=True)
            return
        cache: dict = {}

        def fixed(shape, device):
            key = (tuple(shape), str(device))
            if key not in cache:
                g = torch.Generator(device="cpu").manual_seed(seed)
                cache[key] = torch.normal(
                    mean=0.0, std=1.0, size=tuple(shape),
                    generator=g, dtype=torch.float32).to(device)
            return cache[key]

        model.sample_noise = fixed
        self._golden = seed
        print(f"[GOLDEN] 初期ノイズを seed={seed} の定数に固定", flush=True)

    # ---- ロード ----

    def _load(self):
        import json

        from lerobot.policies.factory import get_policy_class

        ptype = json.loads((POLICY_DIR / "config.json").read_text()).get("type")
        cls = get_policy_class(ptype)
        try:
            return self._load_fast(cls)
        except Exception as e:  # 保険。遅いが確実な経路へ落とす
            print(f"[MyPolicy] 高速ロード失敗（{type(e).__name__}: {e}）。"
                  f"from_pretrained に切り替える", flush=True)
            return cls.from_pretrained(str(POLICY_DIR)).to(self.device)

    def _load_fast(self, cls):
        """乱数初期化を飛ばして重みを直接流し込む。

        全テンソルが from_pretrained と最大絶対差 0.0 で一致することを確認済み。
        """
        import glob

        import torch
        import torch.nn.init as I
        from safetensors.torch import load_file

        from lerobot.configs.policies import PreTrainedConfig

        cfg = PreTrainedConfig.from_pretrained(str(POLICY_DIR))

        # 乱数で埋める関数だけ無効化する。直後に本物の重みで上書きするので結果は変わらない。
        # zeros_/ones_/constant_ は安価かつ意味のある初期化なので触らない。
        names = ["uniform_", "normal_", "trunc_normal_", "xavier_uniform_",
                 "xavier_normal_", "kaiming_uniform_", "kaiming_normal_", "orthogonal_"]
        saved = {n: getattr(I, n) for n in names if hasattr(I, n)}
        noop = lambda t, *a, **k: t  # noqa: E731
        t_normal, t_uniform = torch.Tensor.normal_, torch.Tensor.uniform_
        try:
            for n in saved:
                setattr(I, n, noop)
            torch.Tensor.normal_ = noop
            torch.Tensor.uniform_ = noop
            policy = cls(cfg)
        finally:
            for n, f in saved.items():
                setattr(I, n, f)
            torch.Tensor.normal_ = t_normal
            torch.Tensor.uniform_ = t_uniform

        sd = {}
        for f in sorted(glob.glob(str(POLICY_DIR / "*.safetensors"))):
            if "processor" in os.path.basename(f):
                continue  # 正規化統計は前後処理側が読む
            sd.update(load_file(f, device="cpu"))

        # PaliGemma は埋め込みと出力層で重みを共有し、チェックポイントは lm_head 側だけ持つ。
        # 初期化を止めた状態でこれを放置すると、埋め込みが未初期化メモリのまま残る。
        # 例外は出ず、サーバーは正常応答し、言語埋め込みだけが乱数ゴミになる。
        for emb, lmh in [
            ("model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
             "model.paligemma_with_expert.paligemma.lm_head.weight"),
        ]:
            if emb not in sd and lmh in sd:
                sd[emb] = sd[lmh]

        missing, _ = policy.load_state_dict(sd, strict=False)
        if missing:
            raise RuntimeError(f"重みが埋まらないキーが残った: {list(missing)[:5]}")
        left = [n for n, p in policy.named_parameters() if p.is_meta]
        if left:
            raise RuntimeError(f"meta のまま残ったパラメータ: {left[:5]}")
        policy = policy.to(self.device)
        if FP32:
            import collections
            before = collections.Counter(str(p.dtype) for p in policy.parameters())
            policy = policy.to(dtype=self.torch.float32)
            after = collections.Counter(str(p.dtype) for p in policy.parameters())
            print(f"[FP32] 変換前 {dict(before)} → 変換後 {dict(after)}", flush=True)
            if any(d != "torch.float32" for d in after):
                raise SystemExit("★ float32 に揃わなかった")
        return policy

    def _make_processors(self):
        """lerobot の前後処理（トークナイズと正規化）を組む。

        `make_pre_post_processors` は lerobot.processor.factory ではなく
        lerobot.policies.factory にある（0.6.0 で確認）。
        """
        from lerobot.policies.factory import make_pre_post_processors

        ds_stats = getattr(self.policy, "dataset_stats", None)
        # ★ config の device_processor は 'cuda' 固定で保存されている。
        #   実際に解決したデバイスを渡さないと、CUDA が無い環境で assert に落ちる。
        #   採点環境（CUDA あり）では self.device == "cuda" なので上書きは無害。
        ov = {"device_processor": {"device": self.device}}
        try:
            return make_pre_post_processors(
                policy_cfg=self.cfg, pretrained_path=str(POLICY_DIR),
                dataset_stats=ds_stats,
                preprocessor_overrides=ov, postprocessor_overrides=ov,
            )
        except TypeError:
            return make_pre_post_processors(
                policy_cfg=self.cfg, pretrained_path=str(POLICY_DIR),
                preprocessor_overrides=ov, postprocessor_overrides=ov,
            )

    # ---- 推論 ----

    def _build_batch(self, obs: dict[str, np.ndarray]) -> dict:
        torch = self.torch
        # obs の画像は (128,128,3) uint8。lerobot は (C,H,W) float[0,1] を期待する。
        src = ["agentview_image", "robot0_eye_in_hand_image"]
        # ★ 劣化を検出したエピソードだけ配線を直す。**最初の 1 回で決めて固定する**
        # （フレームごとに切り替えるとチャンクの継ぎ目で挙動が飛ぶ）。
        img_keys = self.img_keys
        if AUTOFIX:
            if self._autofix_on is None:
                sh = _sharpness(np.asarray(obs["agentview_image"]))
                self._autofix_on = sh < AUTOFIX_TH
                print(f"[AUTOFIX] 正面の鮮鋭度 {sh:.0f} "
                      f"（閾値 {AUTOFIX_TH:.0f}）→ "
                      f"{'配線を直す' if self._autofix_on else '現行のまま'}", flush=True)
            if self._autofix_on:
                img_keys = self.img_keys_fixed
        batch = {}
        for i, (key, name) in enumerate(zip(img_keys, src)):
            raw = np.asarray(obs[name])
            # LIBERO のシミュレータが返す画像は学習データに対して 180 度回っている。
            # これを入れないと全タスクが 0.000 になる（A/B で確認済み）。
            # ただしその A/B は現行の割り当てのままだったので、カメラごとに振れるようにした。
            if i in ROT_IDX:
                raw = raw[::-1, ::-1]
            if DENOISE > 0 or DN_LOG:
                sh = _sharpness(raw)
                if DN_LOG:
                    print(f"[SHARP] {name} {sh:.1f}", flush=True)
                if DENOISE > 0 and sh < DENOISE_TH:
                    raw = _unsharp(raw, DENOISE)
            img = np.ascontiguousarray(raw, dtype=np.float32) / 255.0
            t = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)
            batch[key] = t.to(self.device)

        st = build_state(obs)
        batch[self.state_key] = torch.from_numpy(st).unsqueeze(0).to(self.device)
        batch["task"] = self.instruction
        return batch

    def _infer_chunk(self, obs) -> np.ndarray:
        torch = self.torch
        batch = self._build_batch(obs)
        with torch.no_grad():
            batch = self.pre(batch)
            # 前処理を通すとテンソルが CPU に戻ることがある。モデル本体は GPU にあるので揃え直す。
            batch = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else v)
                     for k, v in batch.items()}
            kw = {}
            if RTC_ON and self._raw_chunk is not None:
                # 前チャンクの未実行分。self._idx は再推論の直前なので消費数そのもの。
                left = self._raw_chunk[:, self._idx:, :]
                if left.shape[1] > 0:
                    kw = {"prev_chunk_left_over": left,
                          # 評価は同期実行で、推論中に環境が進まないので遅延は 0。
                          "inference_delay": 0,
                          "execution_horizon": self.n_action_steps}
            chunk = self.policy.predict_action_chunk(batch, **kw)
            chunk = self.post(chunk)
        if isinstance(chunk, dict):
            chunk = chunk.get("action", next(iter(chunk.values())))
        arr = chunk.detach().float().cpu().numpy()
        if arr.ndim == 3:
            arr = arr[0]          # (chunk, action_dim)
        elif arr.ndim == 1:
            arr = arr[None, :]
        return arr

    def _te_action(self, obs) -> np.ndarray:
        """★ 11/05 毎 step 推論 + 重なった予測の平均化(重み exp(-0.01·i)、i=0 が最古)+ 回転 3 次元だけ EMA 0.5。OFT の finals_te と同じ形。"""
        t = self._te_t
        c = np.asarray(self._infer_chunk(obs), dtype=np.float32).reshape(-1, 7)[:TE_WINDOW]
        self._te_buf = [(t0, x) for t0, x in self._te_buf + [(t, c)] if 0 <= t - t0 < len(x)]
        preds = np.stack([x[t - t0] for t0, x in self._te_buf])   # 古い順
        w = np.exp(-0.01 * np.arange(len(preds)))
        a = (preds * w[:, None]).sum(0) / w.sum()
        a[6] = np.sign(a[6]) if a[6] != 0 else preds[-1, 6]
        if self._te_rot is not None:
            a[3:6] = TE_ROT_EMA * a[3:6] + (1 - TE_ROT_EMA) * self._te_rot
        self._te_rot = a[3:6].copy()
        self._te_t += 1
        return a.astype(np.float32)

    def get_action(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        if TE_WINDOW > 0 and self._te_t_first is not None and time.monotonic() - self._te_t_first <= TE_BUDGET_SEC:
            return self._spd(self._te_action(obs))
        if self._chunk is None or self._idx >= min(self.n_action_steps, len(self._chunk)):
            prev_tail = None
            if self._chunk is not None and CHUNK_BLEND > 0:
                prev_tail = self._chunk[min(self._idx, len(self._chunk) - 1)]
            self._chunk = self._infer_chunk(obs)
            self._idx = 0
            self._blend_from = prev_tail
            self._blend_left = CHUNK_BLEND if prev_tail is not None else 0
        a = np.asarray(self._chunk[self._idx], dtype=np.float32).reshape(-1)[:7]
        self._idx += 1
        return self._spd(self._postprocess(a))

    @staticmethod
    def _spd(a: np.ndarray) -> np.ndarray:
        if SPD_SCALE != 1.0 or SPD_ROT != 1.0:
            a = a.copy()
            a[:3] = np.clip(a[:3] * SPD_SCALE, -1.0, 1.0); a[3:6] = np.clip(a[3:6] * SPD_ROT, -1.0, 1.0)
        return a

    def _postprocess(self, a: np.ndarray) -> np.ndarray:
        """全タスク共通の決定論的な整形。滑らかさ指標を上げるためのもの。

        グリッパ（index 6）は素通しする。二値的な指令なので平滑化すると
        把持のタイミングがずれて成功率が落ちる。
        """
        out = a.copy()
        arm = out[:6]

        # チャンク境界の不連続をならす（切り替え直後だけ効く）
        if self._blend_left > 0 and self._blend_from is not None:
            w = self._blend_left / max(CHUNK_BLEND, 1)
            arm = (1.0 - w) * arm + w * np.asarray(
                self._blend_from, dtype=np.float32).reshape(-1)[:6]
            self._blend_left -= 1

        # 変化率制限：1 ステップの跳ねを抑える（jerk に直接効く）
        if SMOOTH_SLEW > 0 and self._prev_action is not None:
            d = arm - self._prev_action[:6]
            arm = self._prev_action[:6] + np.clip(d, -SMOOTH_SLEW, SMOOTH_SLEW)

        # 指数移動平均：高周波成分を落とす（SPARC に効く）
        if SMOOTH_EMA > 0 and self._prev_action is not None:
            arm = SMOOTH_EMA * arm + (1.0 - SMOOTH_EMA) * self._prev_action[:6]

        out[:6] = arm
        # ★ PARC_GRIP_SNAP=1: グリッパ指令を ±1 へ二値化する。
        #   観察走行の実測で、失敗の主因は接触遷移（把持・解放）での躊躇
        #   （中間値のまま最後の数cmを踏み込まない）だった。全タスク共通の
        #   決定論的後段補正は本選ルールで合法（F1監査）。
        if os.environ.get("PARC_GRIP_SNAP", "0") == "1":
            out[6] = 1.0 if out[6] > 0.0 else -1.0
        self._prev_action = out.copy()
        return out

    def reset(self, instruction: str = "", seed: int | None = None) -> None:
        self.instruction = instruction or ""
        # ★ AUTOFIX の判定はエピソード単位。ここで捨てないと前のタスクの判定が残る
        self._autofix_on = None
        # π₀.₅ は flow matching なので推論ごとに乱数を引く。seed を受けないと
        # 同じタスク・同じ初期状態でも軌道が分かれ、paired 比較の分散低減が効かない。
        # 配布ハーネスは /reset の body に seed を入れて送ってくる。
        if seed is not None:
            import random as _random
            _random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            self.torch.manual_seed(seed)
            if self.torch.cuda.is_available():
                self.torch.cuda.manual_seed_all(seed)
        self._chunk = None
        self._idx = 0
        self._te_t, self._te_buf, self._te_rot = 0, [], None
        if self._te_t_first is None:
            self._te_t_first = time.monotonic()
        # RTC が参照する生チャンクも捨てる。残すと前エピソードの未実行分に
        # 引きずられた補正が初手にかかる（同じ理由で _prev_action も捨てている）。
        self._raw_chunk = None
        # 後処理の状態もエピソード境界で必ず捨てる。
        # 残すと前エピソード最後の action が初手に混ざる。
        self._prev_action = None
        self._blend_from = None
        self._blend_left = 0
        if hasattr(self.policy, "reset"):
            try:
                self.policy.reset()
            except Exception:
                pass

    def _warmup(self) -> None:
        """合成観測で 3 回まわし、CUDA カーネルを暖める。"""
        dummy = {
            "agentview_image": np.zeros((128, 128, 3), np.uint8),
            "robot0_eye_in_hand_image": np.zeros((128, 128, 3), np.uint8),
            "robot0_joint_pos": np.zeros(7, np.float32),
            "robot0_eef_pos": np.zeros(3, np.float32),
            "robot0_eef_quat": np.array([0, 0, 0, 1], np.float32),
            "robot0_gripper_qpos": np.zeros(2, np.float32),
        }
        self.reset("pick up the object")
        for _ in range(3):
            self._chunk = None
            self.get_action(dummy)
        self.reset("")
        self._te_t_first = None
        if self.device == "cuda":
            self.torch.cuda.synchronize()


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
