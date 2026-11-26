#!/usr/bin/env python3
"""DPO 用の軌跡を、Mac のローカルだけで収集する（GPU 費用ゼロ）。

    venv/bin/python work/collect_dpo.py [1タスクあたりのエピソード数=6] [タスク数=40]

## なぜ「同一タスク × 複数 seed」なのか
DPO には (観測, 選好行動, 棄却行動) の三つ組が要る。π₀.₅ は flow matching で
推論ごとに乱数を引くので、**同じタスク・同じ初期状態でも seed を変えれば別の軌跡**になる。
成功した seed と失敗した seed を突き合わせれば、同じ状況に対する選好ペアが作れる。

## 評価セットとは交わらせない
RS-SFT のとき「評価と交わらない 200 タスク」で収集したのと同じ理由。
学習データに評価タスクが混ざると、改善が汎化なのか暗記なのか分からなくなる。

## 保存量
生画像だと 29MB/ep（1,000 ep で 29GB）。JPEG q85 なら約 3MB/ep に落ちる。
再開できるようにタスク単位で保存し、既に取れているものは飛ばす。
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "cgl")
os.environ.setdefault("MAGICK_HOME", "/opt/homebrew/opt/imagemagick")
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
# LIBERO-plus の場所。手元は ~/dev/LIBERO-plus、GCP は ~/LIBERO-plus。
# ハードコードすると別マシンで静かに候補 0 件になるので環境変数で差し替える。
LIBERO_ROOT = Path(os.environ.get("PARC_LIBERO", str(Path.home() / "dev/LIBERO-plus")))
sys.path.insert(0, str(LIBERO_ROOT))

import numpy as np  # noqa: E402

# 出力先。**測定用の収集は学習プールと分ける**（PARC_OUT で切り替える）。
# 較正セットは極端な severity を意図的に選ぶので、混ぜると学習データの分布が歪む。
OUT = R / os.environ.get("PARC_OUT", "work/dpo_data")
# 評価する重み。PARC_POLICY で差し替えると、このスクリプトが**ローカル評価器**になる
# （`success = done AND not collided` を採点側と同じ定義で計算しているため）。
#   PARC_POLICY=work/aug_sft/ckpt_2000 PARC_TASKS=work/eval7/eval_set_7cat.csv ...
POLICY = Path(os.environ.get("PARC_POLICY", "/tmp/mpsw/model_weights/policy"))
# トークナイザ等のキャッシュ。既定は POLICY と同じ提出物の中を見る。
# ★ /tmp 直書きにしていたが再起動で消えた（2026-08-14）。POLICY から辿れば一緒に動く。
# ★ Path("") は PosixPath('.') になり **真値** なので `Path(...) or 既定` は動かない
#   （カレントを見に行って「キャッシュに無い」で落ちる）。文字列の段階で分岐する。
CACHE = Path(os.environ["PARC_CACHE"]) if os.environ.get("PARC_CACHE") else POLICY.parent / "hf_cache"
N_EP = int(sys.argv[1]) if len(sys.argv) > 1 else 6
N_TASK = int(sys.argv[2]) if len(sys.argv) > 2 else 40

# --- 深掘りモード ----------------------------------------------------------
# 選好ペア数は「成功数 × 失敗数」なので **エピソード数の 2 乗**に効く。
# 実測: 143 タスク × 8 本で 628 組。うち 82 タスク(57%)は 8/8 か 0/8 で **0 組**だった。
# 収量は 4.4 組/タスクで、理論最大 16 組（成功率 50% のとき）の 27% にとどまる。
# → **ペアが取れると分かっているタスクだけを深掘りする方が、同じ時間で 4〜9 倍効率が良い。**
#
#   PARC_SEED0  : 開始 seed。既存(42-49)と重ねないこと
#   PARC_SUFFIX : 出力ファイル名の接尾辞。既存の npz を上書き・スキップしないために要る
#   PARC_TASKS  : 1 行 1 task_id のファイル。ここに書いたタスクだけ収集する
#   PARC_TASKS_ORDER=file : PARC_TASKS の行の順に回す(既定はカテゴリ round-robin 順。10/29 追加)
#
# 初期状態は既存と同じ並びを引く（`init[ep % len(init)]`）。**これは意図的**で、
# 同じ初期状態から seed だけ変えた軌跡どうしを比べる方が「同じ状況での選好」に近い。
SEED0 = int(os.environ.get("PARC_SEED0", "42"))
# ★ 09/28 足し増し: PARC_INIT_OFF=k で init の k 番目以降を使う(通常は先頭 N_EP 個だけ使い、50 個中 46 個が未使用)。
#   候補 id が尽きたセルを既存タスクの新しい初期状態で埋める。PARC_SUFFIX と別 seed を併用する
INIT_OFF = int(os.environ.get("PARC_INIT_OFF", "0"))
# ★ 10/30 PARC_OBS_SIGMA=σ: 方策に送る観測に、採点の apply_observation_noise(pipeline/environment.py)と同じ形のノイズを足す
#   (画像は N(0, σ×255) を足して 0〜255 に切り詰め、他は N(0, σ))。乱数はエピソードの seed で引く。覚えた成功が崩れないかの確認用
OBS_SIGMA = float(os.environ.get("PARC_OBS_SIGMA", "0") or 0)
# ★ 10/30 夜 PARC_REPLAY=<json>: 方策の代わりに行動列をそのまま再生する(手本の移植、oft_gpu/r3_transplant.py)。json = {task_id: [元の npz, エピソード番号]}。
#   照明・背景・カメラ・ノイズの変種は見た目だけが違い物理は同じ → 同じ基タスク・同じ init の成功を穴の変種で再生する。
#   成否・衝突・保存は普段と同じ(採点の条件で本当に成功したものだけが手本になる。画像は移植先の変種で撮り直し)
REPLAY = json.loads(Path(os.environ["PARC_REPLAY"]).read_text()) if os.environ.get("PARC_REPLAY") else None
# ★ 11/20 夜 PARC_REPLAY_HOLD=N: 追従つき再生("track")で行動列が尽きても done でないとき、最後の手先の位置へ寄せ続ける(指はそのまま・最大 N step)。
#   作り直した手本(retime.py)は接触の抵抗で腕が遅れ、引き出し・つまみが終わる前に行動列が尽きる。元の長さ(meta の n0)は超えない。既定 0 = 従来どおり
REPLAY_HOLD = int(os.environ.get("PARC_REPLAY_HOLD", "0") or 0)
# ★ 11/20 夜 PARC_NO_IMG=1: 画像を記録しない(npz に front_k / wrist_k を入れない)。Mac で行動列だけを作って成否を確かめる再生用
#   (T1/T2 の画像は EGL の機械で撮り直す。Mac は照明の変種の一部を真っ黒に描く)。出力が 1 本 0.6MB → 数十 KB。学習に使う出力には付けない
NO_IMG = os.environ.get("PARC_NO_IMG", "") == "1"
# ★ 10/30 夜 PARC_BON_K=k(1〜): 同じ課題の引き直し(best-of-N)。env の乱数(init・seed・場面のノイズ)は採点と同じのまま、方策側だけ変える:
#   サーバへ渡す seed を seed + 1000k に(π の初期ノイズ)、PARC_BON_SIGMA>0 なら送る画像に別の乱数でノイズ(OFT は決定的なので)。
#   保存する画像・状態は env のまま = 採点と同じ観測で覚えさせる
BON_K = int(os.environ.get("PARC_BON_K", "0") or 0)
BON_SIGMA = float(os.environ.get("PARC_BON_SIGMA", "0") or 0)
# ★ 10/02 指示の差し替えテスト(ユーザーの指示): PARC_INSTR_MAP=<json> {task_id: 方策に送る指示文}。
#   場面と採点(bddl の目標)は元のまま、方策に渡す指示だけ替える。言葉に従えば別の物を取り(衝突扱い)、場面に従えば元の対象を取る。
INSTR_MAP = json.loads(Path(os.environ["PARC_INSTR_MAP"]).read_text()) if os.environ.get("PARC_INSTR_MAP") else {}
# ★ 10/02 置き場所の入れ替えテスト(ユーザーの指示): PARC_POS_SWAP=<json> {task_id: [物 A, 物 B]}。
#   init を置いた直後に 2 つの物の xy だけを入れ替える(z と向きはそれぞれの物のまま)。指示と採点(物の名前で判定)は元のまま。
#   物についていけば成功、元の置き場所へ行けば入れ替えた相手を動かす。
POS_SWAP = json.loads(Path(os.environ["PARC_POS_SWAP"]).read_text()) if os.environ.get("PARC_POS_SWAP") else {}
# ★ 10/04 本当の位置を使う安全フィルタの上限(ユーザーの指示→ 先に上限を測る):
#   PARC_ORACLE_AVOID=1 で、1 步ごとに sim を写して先に試し、対象以外の物が 1mm 以上動く(= 採点の衝突)なら
#   上へ逃がす・その場で止める などの代わりの行動に差し替える。どれも当たるなら元の行動のまま。採点の判定は変えない
ORACLE = os.environ.get("PARC_ORACLE_AVOID") in ("1", "2")
# ★ 10/04 PARC_ORACLE_AVOID=2 は「影」: 先読みだけして行動は差し替えない(先読みが sim を乱さないことの確認用。素の評価とビット一致するはず)
ORACLE_SHADOW = os.environ.get("PARC_ORACLE_AVOID") == "2"
_ORACLE_BUF = [None, None]   # (raw MjModel, 写し用の MjData)


def _oracle_hits(env, act, p0):
    """act を 1 步だけ試して、対象以外の物のどれかが初期位置から 1mm を超えて動くか。試した後は丸ごと元に戻す。
    ★ 10/04 修正: get_state/set_state は time・qpos・qvel しか戻さず、さらに 1 步で
      PandaGripper.current_action(グリッパの積分器、副步ごとに 0.01)・乱数(ノイズ変種の画像加工)・ソルバの warmstart が進んだまま
      → 先読みだけで挙動が変わっていた(グリッパの開閉が約 2 倍速)。MjData を mj_copyData で丸ごと写し、Python 側の状態も戻す"""
    import mujoco as _mj
    rob = getattr(env, "env", env)
    m, d = env.sim.model._model, env.sim.data._data
    if _ORACLE_BUF[0] is not m:
        _ORACLE_BUF[0], _ORACLE_BUF[1] = m, _mj.MjData(m)
    snap = _ORACLE_BUF[1]
    _mj.mj_copyData(snap, m, d)
    ts, ct, dn = getattr(rob, "timestep", None), getattr(rob, "cur_time", None), getattr(rob, "done", None)
    grip = [(r.gripper, np.array(r.gripper.current_action, copy=True)) for r in getattr(rob, "robots", [])
            if hasattr(getattr(r, "gripper", None), "current_action")]
    rs_np, rs_py = np.random.get_state(), random.getstate()
    o2, _, _, _ = env.step(act)
    hit = any(float(np.sum(np.abs(np.asarray(o2[k + "_pos"]) - v0))) > 0.001 for k, v0 in p0.items() if (k + "_pos") in o2)
    _mj.mj_copyData(d, m, snap)
    if ts is not None:
        rob.timestep = ts
    if ct is not None:
        rob.cur_time = ct
    if dn is not None:
        rob.done = dn
    for g, ca in grip:
        g.current_action = ca
    np.random.set_state(rs_np); random.setstate(rs_py)
    return hit


def _oracle_pick(env, a, p0):
    """(実行する行動, 差し替えたか, 差し替えても避けられなかったか)"""
    if not _oracle_hits(env, a, p0):
        return a, False, False
    up = a.copy(); up[2] = min(1.0, max(float(a[2]), 0.0) + 0.5)
    lift = a.copy(); lift[:2] = 0.0; lift[2] = 0.5; lift[3:6] = 0.0
    hold = a.copy(); hold[:6] = 0.0
    for c in (up, lift, hold):
        if not _oracle_hits(env, c, p0):
            return c, True, False
    return a, True, True


def _swap_xy(env, a: str, b: str) -> None:
    od = getattr(getattr(env, "env", env), "objects_dict", {})
    ja, jb = od[a].joints[-1], od[b].joints[-1]
    qa, qb = env.sim.data.get_joint_qpos(ja).copy(), env.sim.data.get_joint_qpos(jb).copy()
    na, nb = qa.copy(), qb.copy()
    na[:2], nb[:2] = qb[:2], qa[:2]
    env.sim.data.set_joint_qpos(ja, na); env.sim.data.set_joint_qpos(jb, nb)
    env.sim.forward()


# ★ 10/03 box の評価(PARC_POLICY_PROTO=json、1 回ごとに "task" で指示を渡す)でも差し替える(以前は official だけで、box の lsw が空振りしていた)


def _model_fingerprint() -> dict:
    """★ どのモデルで測ったかを npz に焼き込む。

    これが無いと **ディレクトリ名しか根拠が無く**、実測で
    「eval7_soup が本当に提出した soup か確認できない」状態になった。
    PARC_MODEL_PATH に重みのディレクトリを渡すと先頭200MBのSHA256を記録する。
    """
    import hashlib
    out = {"model_id": os.environ.get("PARC_MODEL_ID", "")}
    mp = os.environ.get("PARC_MODEL_PATH", "")
    if mp:
        out["model_path"] = mp
        # ★ 旧実装は「第1シャードの先頭200MB」だけを見ていたため、**別モデルでも同じ値**に
        #   なった(box実測: baseline と f5 が共に 66698d13…)。LoRAが触らない前段が
        #   先頭に来るのが原因。全シャード+学習される頭部から、名前・サイズ・先頭/末尾
        #   8MBを混ぜて同定力を持たせる。
        import glob as _g
        parts = sorted(_g.glob(os.path.join(mp, "*.safetensors"))) \
            + sorted(_g.glob(os.path.join(mp, "*_checkpoint.pt")))
        if parts:
            h = hashlib.sha256()
            for f in parts:
                sz = os.path.getsize(f)
                h.update(f"{os.path.basename(f)}:{sz}|".encode())
                with open(f, "rb") as fh:
                    h.update(fh.read(8 * 1024 * 1024))
                    if sz > 16 * 1024 * 1024:
                        fh.seek(-8 * 1024 * 1024, os.SEEK_END)
                        h.update(fh.read())
            out["model_sha256_head"] = h.hexdigest()[:16]
            out["model_hash_scheme"] = "shards+head/8MBx2/v2"
    if not out["model_id"] and not out.get("model_sha256_head"):
        print("★ 警告: PARC_MODEL_ID / PARC_MODEL_PATH が未設定。"
              "この評価は後からモデルを同定できない", flush=True)
    return out


MODEL_FP = _model_fingerprint()
# ★ ローカル既定 300 / 本番は 600（pipeline/config.py:53）。OFT 産プールは 25.2% が
#   300 到達で頭打ちだった。提出判断の評価は PARC_MAX_STEPS=600 で回すこと
MAX_STEPS = int(os.environ.get("PARC_MAX_STEPS", "300"))
SUFFIX = os.environ.get("PARC_SUFFIX", "")
TASKS_FILE = os.environ.get("PARC_TASKS", "")
# ★ 復帰行動の合成（仮説「RIS が他カテゴリを上げるのは、想定外の状態からの復帰を教えるから」2026-09-07）。
#   PARC_PREROLL=K      : 記録前に K 步のランダム行動で腕の開始姿勢を乱す（RIS 型。物体は動かさない小振幅）
#   PARC_KICK=n,len,mag : エピソード中 n 回、len 步だけランダム行動を**実行**し、ラベルには教師の行動を残す（DART 型）。
#   どちらも既定 0 で従来と同一。採用ゲート（成功∧非衝突）は変えない。
PREROLL = int(os.environ.get("PARC_PREROLL", "0"))
#   PARC_RIS=0.15       : リセット直後にロボットの 7 関節角へ一様±この値[rad]を足す(LIBERO-plus の RIS と同型。rh_official.py --ris と同じ)
RIS = float(os.environ.get("PARC_RIS", "0"))
#   PARC_DIVERSE=1      : 乱しの強さをエピソード毎に散らす(RIS 0.05〜0.30 rad、押し 1〜3 回 × 4〜8 步 × 0.3〜0.6)。「多様なものがいい」(09/07)
DIVERSE = os.environ.get("PARC_DIVERSE", "0") == "1"
_k = [float(x) for x in os.environ.get("PARC_KICK", "0,0,0").split(",")]
KICK_N, KICK_LEN, KICK_MAG = int(_k[0]), int(_k[1]), float(_k[2])
# 画像キーの割り当て。**既定は "fixed"（＝提出物とは違う）**。
#   fixed / current / auto  … 詳細は下の使用箇所のコメント
# ★ PARC_POLICY_URL を立てると、ローカルの方策ではなく HTTP の推論サーバを呼ぶ。
# OpenVLA-OFT は transformers 4.40.1 を要求し、LIBERO/robosuite と同居できないため、
# 提出物と同じくシミュレータと方策を分離する。8 ステップ分のチャンクが返る前提。
POLICY_URL = os.environ.get("PARC_POLICY_URL", "")
# ★ HTTP サーバの話し方。
#   json     : ルートに独自 JSON を POST し 8 步分のチャンクを受ける(oft_gpu/oft_server_ab.py 向け。従来の既定)
#   official : 採点ハーネスと同じ msgpack の /reset・/act(finals_sub / finals_pi の policy_server.py そのもの)。
#              チャンクの切り方・画像配線・逆正規化は**サーバ側=提出物の既定**になる。
#              1 步ずつ /act を呼ぶ(サーバが内部でチャンクを消費する)。Runpod の収集はこちら。
POLICY_PROTO = os.environ.get("PARC_POLICY_PROTO", "json")
WIRING = os.environ.get("PARC_WIRING", "fixed")
WIRING_TH = float(os.environ.get("PARC_WIRING_TH", "400"))
# 180 度回転をカメラごとに切り替える。policy_server.py と同じ意味。
#   "0,1"（既定）… 両方回す / "0" … 正面だけ / "1" … 手首だけ / "" … 回さない
ROT_IDX = {int(x) for x in os.environ.get("PARC_ROT", "0,1").split(",") if x.strip().isdigit()}
# チャンクを何步実行してから再計画するか。既定は OFT が 8（NUM_ACTIONS_CHUNK）、
# π₀.₅ が 10（提出物の n_action_steps）。
# ★ 短くすると再計画が増え、初期姿勢のズレを早く補正できる可能性がある
#   （Robot Initial States が −37pt と唯一の大敗のため試す）。
#   ただし原典は「NUM_ACTIONS_CHUNK と揃えないと落ちる」と警告している。
CHUNK_EXEC = int(os.environ.get("PARC_CHUNK", "0")) or (8 if os.environ.get("PARC_POLICY_URL") else 10)
if POLICY_URL and POLICY_PROTO == "official":
    CHUNK_EXEC = 1      # 1 步ごとに /act。チャンクの消費はサーバが持つ

# ★ state の回転成分の規約。**局所推論ブランチ専用**（HTTP ブランチはサーバ側が決める）。
#   quat3     : eef_quat[:3] をそのまま入れる（従来の既定。過去の全ローカル評価はこれ）
#   axisangle : policy_server.py の build_state と同一（＝提出物・本番と一致）
#   正規化統計は axis-angle 側で作られているため、quat3 は正規化後に第4次元が
#   −6.5σ に張り付き、256bin 離散化で bin0 に潰れる。つまり **その次元の情報が死ぬ**。
#   既定を変えると過去の基線と比較できなくなるので、既定は quat3 のまま残す。
STATE_ROT = os.environ.get("PARC_STATE", "quat3")


def quat2axisangle(quat) -> "np.ndarray":
    """policy_server.py:quat2axisangle と同一。(x, y, z, w) → axis-angle (3,)。"""
    q = np.asarray(quat, dtype=np.float64)
    w = float(np.clip(q[3], -1.0, 1.0))
    den = np.sqrt(1.0 - w * w)
    if den < 1e-8:
        return np.zeros(3, dtype=np.float32)
    return (q[:3] * 2.0 * np.arccos(w) / den).astype(np.float32)


def _state_rot(quat) -> "np.ndarray":
    """state の回転 3 次元を作る。PARC_STATE で規約を切り替える。"""
    if STATE_ROT == "axisangle":
        return quat2axisangle(quat)
    return np.asarray(quat, np.float32)[:3]


def _sharpness(img_u8) -> float:
    """policy_server.py:_sharpness と同一式（ラプラシアン分散）。値が小さいほどぼけている。"""
    g = img_u8[..., 0] * 0.299 + img_u8[..., 1] * 0.587 + img_u8[..., 2] * 0.114
    lap = (g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:] - 4.0 * g[1:-1, 1:-1])
    return float(lap.var())


# 接尾辞 `_d2` から収集回を決める（明示指定 PARC_ROUND があればそちら）。
# meta に書いておくと、後からファイル名に依存せず浅い/深いを分けられる。
ROUND = int(os.environ.get("PARC_ROUND", "0")) or (
    int(re.match(r"^_d(\d+)$", SUFFIX).group(1)) if re.match(r"^_d(\d+)$", SUFFIX) else 1)


def _act_retry(remote, obs_dict, tries=40, wait=15):
    """★ サーバが焼き込み(u40)の OOM や再起動で一時的に 500 / 接続不可を返すことがある(09/07 に 2 回)。
    最大 tries×wait 秒(既定 10 分)待って再試行し、それでも駄目なら例外(従来どおり)。"""
    for i in range(tries):
        try:
            return remote.get_action(obs_dict)
        except Exception as e:
            if i == tries - 1:
                raise
            if i == 0 or i % 8 == 7:
                print(f"  [act 再試行 {i+1}/{tries}] {type(e).__name__}: {str(e)[:80]}", flush=True)
            time.sleep(wait)


def load_policy():
    """提出サーバと同じ構成で読む。device_processor は config が cuda 固定なので上書きする。"""
    os.environ["HF_HUB_CACHE"] = str(CACHE)
    os.environ["HF_HOME"] = str(CACHE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path.insert(0, str(R / "work/repack/vendor"))
    # ★ huggingface_hub は import 時に env を定数へ焼き込む。ここで setenv しても
    #   既に import 済みなら効かない。実効値を必ず出す（見えないと切り分け不能）。
    from huggingface_hub import constants as _hc
    print(f"HF キャッシュ 実効値 {_hc.HF_HUB_CACHE}", flush=True)
    print(f"  offline={_hc.HF_HUB_OFFLINE}  存在={Path(_hc.HF_HUB_CACHE).is_dir()}", flush=True)
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.pi05.modeling_pi05 import PI05Policy

    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    pol = PI05Policy.from_pretrained(str(POLICY)).to(dev).eval()
    pre, post = make_pre_post_processors(
        pol.config, str(POLICY),
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}},
    )
    return pol, pre, post, dev, torch


def _candidates() -> dict[str, list]:
    """評価セットと交わらず、bddl / init が解決できるタスクをカテゴリ別に返す。

    `pick_tasks`（round-robin で n 件取る）と `_lookup`（名指しで引く）の両方から使う。
    **bddl / init の存在検証を省くと register は通るが env 生成時に落ちる**（実際に踏んだ）。
    """
    tc = json.load(open(os.environ.get("PARC_TC", "/tmp/tc.json")))
    used = set()
    for f in ("eval_set_7cat.csv", "eval_set_7cat_confirm.csv", "eval_set_noise_strat.csv"):
        p = R / "work/eval7" / f
        if p.exists():
            used |= {r["task_id"] for r in csv.DictReader(p.open())}
    # ★ 評価セットの除外は「学習データに評価タスクを混ぜない」ための安全装置。
    # 評価そのものを回すときだけ PARC_EVAL=1 で解除する。
    # **解除したまま収集すると学習データが汚染される**ので、出力先を必ず分けること。
    if os.environ.get("PARC_EVAL") == "1":
        print(f"★ PARC_EVAL=1: 評価セット {len(used)} タスクの除外を解除した。"
              "学習プールに書き込まないこと（PARC_OUT を分ける）")
        used = set()
    # gen_eval7.py と同じく bddl と init の存在を確認する。
    # ここを省くと register は通るが env 生成時に init が見つからず落ちる（実際に踏んだ）。
    import re as _re2
    root = LIBERO_ROOT / "libero/libero"
    STRIP = _re2.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                         r"|_level\d+_sample\d+")
    VIEW2 = _re2.compile(r"_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$")
    bddl_have, init_have = set(), set()
    for d in (root / "bddl_files").iterdir() if (root / "bddl_files").is_dir() else []:
        for f in d.glob("*.bddl"):
            bddl_have.add((d.name, f.stem))
    for d in (root / "init_files").iterdir() if (root / "init_files").is_dir() else []:
        for f in d.glob("*.pruned_init"):
            init_have.add((d.name, f.name[: -len(".pruned_init")]))
    # ★ 10/31 物体配置の *_moved_level*(185 課題)は init が libero_newobj/<suite>/<フル ID>.pruned_init にだけある
    #   (compe/t1/register.py の newobj の分岐 = 公式 compe/t2/register.py と同じ所から読む)。剥がした名前の init が無いので
    #   ここで「解決できない」として全部落としていた(採点では起動できる = 手本 0 本の穴だった)
    newobj_have = set()
    for d in (root / "init_files/libero_newobj").iterdir() if (root / "init_files/libero_newobj").is_dir() else []:
        for f in d.glob("*.pruned_init"):
            newobj_have.add((d.name, f.name[: -len(".pruned_init")]))

    by_cat: dict[str, list] = {}
    skipped = 0
    for suite, items in tc.items():
        for it in items:
            if it["name"] in used:
                continue
            base = VIEW2.sub("", it["name"])
            if (suite, base) not in bddl_have:
                skipped += 1; continue
            if (suite, STRIP.sub("", base)) not in init_have and not (
                    ("_add_" in base or "_level" in base) and (suite, base) in newobj_have):
                skipped += 1; continue
            by_cat.setdefault(it["category"], []).append(
                {"suite": suite, "task_id": it["name"], "category": it["category"]})
    print(f"bddl/init が解決できず除外: {skipped:,} タスク")
    return by_cat


def _lookup(names: set[str]) -> list[dict]:
    """名指しした task_id を候補全体から引き当てる。

    `pick_tasks` はカテゴリ round-robin で N_TASK 件しか取らないので、
    名指しのタスク（較正セットなど）がその中に入らない。ここで補う。
    """
    out = []
    for v in _candidates().values():
        out += [t for t in v if t["task_id"] in names]
    return out


def pick_tasks(n: int) -> list[dict]:
    """評価セットと交わらないタスクを、カテゴリ横断で均等に取る。"""
    by_cat = _candidates()
    rng = random.Random(20260810)
    cats = sorted(by_cat)
    for c in cats:
        rng.shuffle(by_cat[c])
    out, i = [], 0
    while len(out) < n and any(by_cat[c] for c in cats):
        c = cats[i % len(cats)]; i += 1
        if by_cat[c]:
            out.append(by_cat[c].pop())
    return out


def out_path(task_id: str) -> Path:
    """保存先。**task_id の末尾を切り落とさない。**

    以前は `task_id[:80]` を名前にしていたが、LIBERO-plus の task_id は
    `..._view_0_0_100_0_0_initstate_0_noise_43` のように長く、
    **80 文字で切ると `_noise_43` が消えて 8 つの severity が同じ名前になる**。
    最初の 1 つだけ書かれ残りが「既にあり」で飛ばされる（較正セットで 32 条件が 4 条件に潰れた）。
    先頭 72 文字 + 全体のハッシュ 8 文字で一意にする。
    """
    h = hashlib.sha1(task_id.encode()).hexdigest()[:8]
    return OUT / f"{task_id[:72]}_{h}{SUFFIX}.npz"


def existing(task_id: str) -> Path | None:
    """既に収集済みならそのパスを返す。**旧名（80 文字切り）も見る**。

    既存 158 ファイルは旧名で保存されている。新名だけを見ると全部再収集になる。
    """
    for p in (out_path(task_id), OUT / f"{task_id[:80]}{SUFFIX}.npz"):
        if p.exists():
            return p
    return None


def jpg(img: np.ndarray) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(b, "JPEG", quality=85)
    return b.getvalue()


def _home_action(obs, tgt, hs, tol_p=0.0015, tol_r=0.02, tol_v=0.0005, max_steps=60):
    """★ 10/30 夜 RIS の移植: 腕の出だしだけが違う変種で、移植元の初期の手先(位置 3 + quat 4)へ OSC の差分で寄せる。
    揃って止まったら None(ここから行動列を再生)。OSC_POSE の差分は位置 0.05 m・回転 0.5 rad が ±1(robosuite 既定)、回転は世界座標で左から掛かる。"""
    from robosuite.utils import transform_utils as T
    p = np.asarray(obs["robot0_eef_pos"], np.float64); q = np.asarray(obs["robot0_eef_quat"], np.float64)
    v = 0.0 if hs.get("p") is None else float(np.abs(p - hs["p"]).max()); hs["p"] = p
    dp = np.asarray(tgt[:3], np.float64) - p
    dr = T.quat2axisangle(T.quat_multiply(np.asarray(tgt[3:7], np.float64), T.quat_inverse(q)))
    hs["n"] = hs.get("n", 0) + 1
    if (np.abs(dp).max() < tol_p and np.linalg.norm(dr) < tol_r and v < tol_v) or hs["n"] > max_steps:
        hs["err"] = [float(np.abs(dp).max()), float(np.linalg.norm(dr))]
        return None
    a = np.zeros(7, np.float32)
    a[:3] = np.clip(dp / 0.05, -1, 1); a[3:6] = np.clip(dr / 0.5, -1, 1); a[6] = -1.0
    return a


def _track_action(a, obs, src_s, kp=0.5, kr=0.5):
    """★ 10/30 夜 RIS の移植の追従: 再生中、移植元の同じ step の手先(位置・quat)とのずれを OSC の差分で足して戻す。
    腕の姿勢(冗長自由度)が違うと同じ差分でも手先の動きが少しずれるのを、毎 step 小さく打ち消す。グリッパはそのまま。"""
    from robosuite.utils import transform_utils as T
    p = np.asarray(obs["robot0_eef_pos"], np.float64); q = np.asarray(obs["robot0_eef_quat"], np.float64)
    dp = np.asarray(src_s[:3], np.float64) - p
    dr = T.quat2axisangle(T.quat_multiply(np.asarray(src_s[3:7], np.float64), T.quat_inverse(q)))
    a = np.asarray(a, np.float32).copy()
    a[:3] = np.clip(a[:3] + kp * dp / 0.05, -1, 1); a[3:6] = np.clip(a[3:6] + kr * dr / 0.5, -1, 1)
    return a


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = pick_tasks(N_TASK)
    if TASKS_FILE:
        want = {l.strip() for l in Path(TASKS_FILE).read_text().splitlines() if l.strip()}
        tasks = [t for t in tasks if t["task_id"] in want]
        missing = want - {t["task_id"] for t in tasks}
        if missing:
            # pick_tasks は N_TASK 件をカテゴリ round-robin で取るので、
            # 名指ししたタスクがその中に入らないことがある（較正セットで実際に踏んだ）。
            # 足りない分は候補全体から直接引き当てる。
            tasks += _lookup(missing)
            still = want - {t["task_id"] for t in tasks}
            if still:
                # ★ 較正セット(名指し必須)は従来どおり停止。生産用途は
                #   PARC_TASKS_LENIENT=1 で「解決できない分を除外して続行」できる。
                if os.environ.get("PARC_TASKS_LENIENT") == "1":
                    print(f"★ {len(still)} 件は解決できないため除外して続行: "
                          + " / ".join(sorted(still)[:3]))
                else:
                    raise SystemExit(f"★ {len(still)} 件が候補全体にも無い: "
                                     + " / ".join(sorted(still)[:3]))
        if os.environ.get("PARC_TASKS_ORDER") == "file":
            # ★ 10/29 ファイルの順に回す。既定は pick_tasks のカテゴリ round-robin 順(+ 足りない分を末尾)のままで、
            #   r3_datagen.sh の「T1 → T2 の順」が効かず 6 カテゴリ均等に混ざっていた(827 本で各 137 本)
            rank = {tid: i for i, tid in enumerate(l.strip() for l in Path(TASKS_FILE).read_text().splitlines() if l.strip())}
            tasks.sort(key=lambda t: rank.get(t["task_id"], len(rank)))
        print(f"深掘りモード: {len(tasks)} タスクに限定 / seed {SEED0}-{SEED0+N_EP-1} / "
              f"接尾辞 '{SUFFIX}'")
    print(f"収集対象 {len(tasks)} タスク × {N_EP} エピソード = {len(tasks)*N_EP} 本")

    # register.py はここに書かれたタスクしか解決できない。
    # instruction を空にすると register.py:124 がそのまま TaskInfo.language に入れ、
    # **方策に指示文が渡らないまま動く**（疎通確認で気づいた。エラーは出ない）。
    # bddl の (:language ...) から取る。
    import re as _re
    import urllib.parse as _up
    import urllib.request as _ur
    RAW = "https://raw.githubusercontent.com/sylvestf/LIBERO-plus/main"
    VIEW = _re.compile(r"_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$")

    def instruction_of(suite: str, task_id: str) -> str:
        base = VIEW.sub("", task_id)
        local = (LIBERO_ROOT / "libero/libero/bddl_files"
                 / suite / f"{base}.bddl")
        try:
            txt = local.read_text() if local.exists() else _ur.urlopen(
                f"{RAW}/libero/libero/bddl_files/{suite}/{_up.quote(base)}.bddl",
                timeout=60).read().decode("utf-8")
        except Exception:
            return ""
        m = _re.search(r"\(:language\s+(.+?)\)", txt, _re.S)
        return " ".join(m.group(1).split()).strip('"') if m else ""

    # ★ 並列収集では PARC_T1_TASKS_CSV でプロセス別のファイルにする(register.py も同じ変数を見る)
    dst = Path(os.environ["PARC_T1_TASKS_CSV"]) if os.environ.get("PARC_T1_TASKS_CSV") \
        else R / "compe/t1/T1_TASKS.csv"
    dst.parent.mkdir(parents=True, exist_ok=True)
    kept = []
    with dst.open("w", newline="") as f:
        w = csv.DictWriter(f, ["task_num", "task_id", "instruction", "libero_plus_id",
                               "suite", "category", "difficulty_level"])
        w.writeheader()
        for t in tasks:
            ins = instruction_of(t["suite"], t["task_id"])
            if not ins:
                print(f"  ★ instruction を取れないので除外: {t['task_id'][:50]}")
                continue
            t["instruction"] = ins
            w.writerow({"task_num": len(kept), "task_id": t["task_id"], "instruction": ins,
                        "libero_plus_id": len(kept), "suite": t["suite"],
                        "category": t["category"], "difficulty_level": ""})
            kept.append(t)
    tasks = kept
    print(f"instruction を取得できた {len(tasks)} タスクで収集する")

    from pipeline.config import EvalConfig, PerturbationConfig
    from pipeline.environment import EnvironmentManager, parse_obj_of_interest

    remote = None
    if POLICY_URL:
        print(f"HTTP 推論サーバを使う: {POLICY_URL}（ローカル方策は読まない / 話し方 {POLICY_PROTO}）")
        pol = pre = post = None; dev = "http"
        import torch  # 乱数固定にだけ使う
        if POLICY_PROTO == "official":
            from pipeline.remote_policy import RemotePolicyClient
            remote = RemotePolicyClient(server_url=POLICY_URL, timeout_sec=180)
            remote.wait_for_server(timeout=120)
    elif REPLAY is not None:
        print(f"行動列の再生(手本の移植): {len(REPLAY)} 課題。方策は読まない")
        pol = pre = post = None; dev = "replay"
        import torch  # 乱数固定にだけ使う
    else:
        pol, pre, post, dev, torch = load_policy()
    print(f"方策を {dev} に載せた")

    em = EnvironmentManager(EvalConfig())
    infos = {i.name: i for i in em.get_task_infos("libero_t1")}

    n_done = n_succ = 0
    t_start = time.time()
    for ti, t in enumerate(tasks):
        f_out = out_path(t["task_id"])
        if existing(t["task_id"]):
            print(f"[{ti+1}/{len(tasks)}] 既にあり: {t['task_id'][:50]}")
            continue
        info = infos.get(t["task_id"])
        if info is None:
            print(f"[{ti+1}/{len(tasks)}] ★ 未登録: {t['task_id'][:50]}"); continue
        if not info.language:
            raise SystemExit(f"★ 指示文が空: {t['task_id'][:50]}。"
                             "方策が言語条件なしで動くので中断する")
        rep_acts = rep_home = rep_track = None
        if REPLAY is not None:
            if t["task_id"] not in REPLAY:
                print(f"[{ti+1}/{len(tasks)}] ★ 再生元が無い: {t['task_id'][:50]}"); continue
            _rf, _ri, *_ro = REPLAY[t["task_id"]]
            _rz = np.load(_rf, allow_pickle=True)
            rep_acts = np.asarray(_rz[f"action_{int(_ri)}"], np.float32)
            if "home" in _ro:   # RIS: 先に移植元の初期の手先へ寄せてから再生する
                rep_home = np.asarray(_rz[f"state_{int(_ri)}"][0][:7], np.float64)
            rep_track = np.asarray(_rz[f"state_{int(_ri)}"], np.float64) if "track" in _ro else None   # 再生中も元の手先へ寄せ続ける
            rep_hold = 0
            if REPLAY_HOLD and rep_track is not None:
                try:
                    _n0 = int(json.loads(str(_rz["meta"])).get("n0", 0))
                except Exception:
                    _n0 = 0
                rep_hold = max(0, min(REPLAY_HOLD, _n0 - len(rep_acts)))

        try:
            interest = parse_obj_of_interest(info.bddl_file)
            env = em.create_env(info)
        except Exception as e:
            print(f"[{ti+1}/{len(tasks)}] ★ 環境失敗 {type(e).__name__}"); continue

        eps = []
        try:
            init = em.get_perturbed_init_states(info, PerturbationConfig(), N_EP + INIT_OFF)[INIT_OFF:]
            # _SUFFIX_RE が接尾辞を剥がすため、別タスクの init を引くことがある。
            # 次元が合わないと set_state_from_flattened が ValueError で落ちるので、
            # 1 本試して駄目ならこのタスクを飛ばす（評価ハーネスは同じ穴を踏むが、
            # 収集は途中で止まると全部無駄になるため個別に握りつぶす）。
            env.reset()
            try:
                env.sim.set_state_from_flattened(init[0])
            except ValueError as e:
                print(f"[{ti+1}/{len(tasks)}] ★ init の次元不一致で除外: {str(e)[:60]}")
                continue
            for ep in range(N_EP):
                seed = SEED0 + ep
                random.seed(seed); np.random.seed(seed % (2**32))
                torch.manual_seed(seed)
                if dev == "mps":
                    torch.mps.manual_seed(seed)

                env.reset()
                env.sim.set_state_from_flattened(init[ep % len(init)])
                env.sim.forward()
                if t["task_id"] in POS_SWAP:
                    _swap_xy(env, *POS_SWAP[t["task_id"]])
                ris_e, kn_e, kl_e, km_e = RIS, KICK_N, KICK_LEN, KICK_MAG
                if DIVERSE:
                    ris_e = float(np.random.uniform(0.05, 0.30)); kn_e = int(np.random.randint(1, 4))
                    kl_e = int(np.random.randint(4, 9)); km_e = float(np.random.uniform(0.3, 0.6))
                if ris_e > 0:
                    for jn in env.sim.model.joint_names:
                        if jn.startswith("robot0_joint"):
                            ad = env.sim.model.get_joint_qpos_addr(jn)
                            ad = ad[0] if isinstance(ad, tuple) else ad
                            env.sim.data.qpos[ad] += float(np.random.uniform(-ris_e, ris_e))
                    env.sim.forward()
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                if PREROLL > 0:
                    # 並進・回転に一様ノイズ、z は上向き寄り（机に押し付けない）。グリッパは開のまま
                    pm = KICK_MAG if KICK_MAG > 0 else 0.4
                    pr = np.random.uniform(-pm, pm, size=(PREROLL, 6)).astype(np.float32)
                    pr[:, 2] = np.abs(pr[:, 2]) * 0.5
                    for i in range(PREROLL):
                        obs, _, _, _ = env.step(np.concatenate([pr[i], [-1.0]]).astype(np.float32)[:dim])
                kick_at = set()
                if kn_e > 0 and kl_e > 0:
                    for t0 in np.random.randint(20, max(21, MAX_STEPS - 60), size=kn_e):
                        kick_at.update(range(int(t0), int(t0) + kl_e))

                p0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                      if k.endswith("_pos") and not k.startswith("robot0")
                      and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in interest}
                disp = {k: 0.0 for k in p0}

                front, wrist, states, acts, joints = [], [], [], [], []
                n_veto = n_veto_fail = 0
                chunk, idx = None, 0
                if remote is not None:
                    # 採点ハーネスと同じ: エピソード毎に指示文と seed を /reset で渡す
                    remote.reset(instruction=INSTR_MAP.get(t["task_id"], info.language), seed=seed + 1000 * BON_K)
                _bon_rng = (np.random.default_rng([BON_K, int(hashlib.sha1(t["task_id"].encode()).hexdigest()[:8], 16), ep])
                            if BON_K and BON_SIGMA > 0 else None)   # env の乱数(np.random)を消費しない別の乱数
                autofix_on = None      # AUTOFIX はエピソード単位で 1 回決める
                done = False
                rep_off = None if rep_home is not None else 0; home_st = {}
                for step in range(MAX_STEPS):
                    if rep_acts is not None:
                        a_h = None
                        if rep_off is None:
                            a_h = _home_action(obs, rep_home, home_st)
                            if a_h is None:
                                rep_off = step
                        if a_h is not None:
                            chunk, idx = a_h[None], 0
                        else:
                            if step - rep_off >= len(rep_acts):
                                if rep_track is None or step - rep_off >= len(rep_acts) + rep_hold:
                                    break
                                _ha = rep_acts[-1].copy(); _ha[:6] = 0.0      # 尽きた後: 腕の指令は 0 にして最後の手先へ寄せるだけ
                                chunk, idx = _track_action(_ha, obs, rep_track[-1])[None], 0
                            else:
                                chunk, idx = rep_acts[step - rep_off:step - rep_off + 1], 0
                                if rep_track is not None:
                                    chunk = _track_action(chunk[0], obs, rep_track[step - rep_off])[None]
                    elif chunk is None or idx >= CHUNK_EXEC:
                        if remote is not None:
                            # ★ official: サーバが使う 5 キーだけ msgpack で送り、1 行動を受ける
                            _o = {k: np.asarray(obs[k]) for k in (
                                "agentview_image", "robot0_eye_in_hand_image",
                                "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos")}
                            if OBS_SIGMA > 0:
                                _o = {k: (np.clip(v + np.random.normal(0, OBS_SIGMA * 255, v.shape), 0, 255).astype(v.dtype)
                                          if "image" in k else (v + np.random.normal(0, OBS_SIGMA, v.shape)).astype(v.dtype))
                                      for k, v in _o.items()}
                            if _bon_rng is not None:
                                _o = {k: (np.clip(v + _bon_rng.normal(0, BON_SIGMA * 255, v.shape), 0, 255).astype(v.dtype)
                                          if "image" in k else v) for k, v in _o.items()}
                            _a = _act_retry(remote, _o)
                            chunk = np.asarray(_a, dtype=np.float32).reshape(1, -1)
                            idx = 0
                        elif POLICY_URL:
                            # ★ HTTP 推論。回転・リサイズ・state の整形はサーバ側で行う
                            # （モデルごとに規約が違うため。OFT は quat2axisangle を使う）。
                            import urllib.request as _u
                            req = _u.Request(POLICY_URL, method="POST",
                                             headers={"Content-Type": "application/json"},
                                             data=json.dumps({
                                                 "agentview": np.asarray(obs["agentview_image"]).tolist(),
                                                 "wrist": np.asarray(obs["robot0_eye_in_hand_image"]).tolist(),
                                                 "state": np.concatenate([
                                                     np.asarray(obs["robot0_eef_pos"], np.float64),
                                                     np.asarray(obs["robot0_eef_quat"], np.float64),
                                                     np.asarray(obs["robot0_gripper_qpos"], np.float64)]).tolist(),
                                                 "task": INSTR_MAP.get(t["task_id"], info.language),
                                                 "unnorm_key": t.get("suite", "libero_10"),
                                             }).encode())
                            with _u.urlopen(req, timeout=120) as rsp:
                                rj = json.loads(rsp.read())
                            if "error" in rj:
                                raise RuntimeError(rj["error"])
                            chunk = np.asarray(rj["actions"], dtype=np.float32)
                            idx = 0
                        else:
                            # ★ 回転はカメラごとに切り替える（PARC_ROT、既定 "0,1" で両方）。
                            # 過去の「正面の回転を外すと −48.6pt」は**カメラが入れ替わったまま**
                            # 測った結果であり、実際に検証されたのは
                            # 「手首画像を image 枠に入れるときは回転が要る」だけ。
                            # 配線を直した後に正面の回転が要るかは未検証。
                            _f = np.asarray(obs["agentview_image"])
                            _w = np.asarray(obs["robot0_eye_in_hand_image"])
                            if 0 in ROT_IDX:
                                _f = _f[::-1, ::-1]
                            if 1 in ROT_IDX:
                                _w = _w[::-1, ::-1]
                            fr = np.transpose(_f, (2, 0, 1)).astype(np.float32) / 255.0
                            wr = np.transpose(_w, (2, 0, 1)).astype(np.float32) / 255.0
                            # ★ 画像キーの割り当て。**このスクリプトの既定は「直した配線」で、
                            # 提出物（policy_server.py の既定）とは違う。**比較するには揃えること。
                            #   fixed   : image=正面 / image2=手首          （＝PARC_IMGFIX=1）
                            #   current : empty_camera_0=正面 / image=手首  （＝提出物の既定）
                            #   auto    : 正面の鮮鋭度 < 閾値なら fixed、それ以外 current
                            if WIRING == "auto" and autofix_on is None:
                                _sh = _sharpness(np.asarray(obs["agentview_image"]))
                                autofix_on = _sh < WIRING_TH
                                # ★ 判定を必ず残す。閾値は npz の JPEG 画像で較正したが、
                                # ここに来るのは MuJoCo の生画像で、圧縮が無いぶん値が高い。
                                # 記録が無いと「常に劣化と判定していた」に気づけない。
                                print(f"[AUTOFIX] 鮮鋭度 {_sh:.0f} (閾値 {WIRING_TH:.0f}) → "
                                      f"{'配線を直す' if autofix_on else '現行のまま'}", flush=True)
                            use_fixed = (WIRING == "fixed"
                                         or (WIRING == "auto" and autofix_on))
                            if use_fixed:
                                imgs = {"observation.images.image": fr,
                                        "observation.images.image2": wr}
                            else:
                                imgs = {"observation.images.empty_camera_0": fr,
                                        "observation.images.image": wr}
                            b = {**imgs,
                                 "observation.state": np.concatenate([
                                     np.asarray(obs["robot0_eef_pos"], np.float32),
                                     _state_rot(obs["robot0_eef_quat"]),
                                     np.asarray(obs["robot0_gripper_qpos"], np.float32)]).astype(np.float32),
                                 "task": INSTR_MAP.get(t["task_id"], info.language)}
                            bt = {k: (torch.as_tensor(v)[None] if isinstance(v, np.ndarray) else v)
                                  for k, v in b.items()}
                            with torch.no_grad():
                                bb = pre(bt)
                                bb = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
                                      for k, v in bb.items()}
                                out = pol.predict_action_chunk(bb)
                                out = post(out)
                            if isinstance(out, dict):
                                out = out.get("action", next(iter(out.values())))
                            chunk = out.detach().float().cpu().numpy()
                            if chunk.ndim == 3:
                                chunk = chunk[0]
                            idx = 0

                    if not NO_IMG:
                        front.append(jpg(obs["agentview_image"]))
                        wrist.append(jpg(obs["robot0_eye_in_hand_image"]))
                    if os.environ.get("PARC_REC_JOINT") == "1":                 # ★10/12 関節位置も記録(採点の関節 jerk を手元で出すため)
                        joints.append(np.asarray(obs["robot0_joint_pos"], np.float32))
                    states.append(np.concatenate([
                        np.asarray(obs["robot0_eef_pos"], np.float32),
                        np.asarray(obs["robot0_eef_quat"], np.float32),
                        np.asarray(obs["robot0_gripper_qpos"], np.float32)]))
                    a = np.asarray(chunk[idx], np.float32).reshape(-1)[:7]
                    acts.append(a)
                    idx += 1

                    a_exec = a
                    if step in kick_at:
                        # ラベルは教師の a のまま、実行だけランダムに押す（グリッパは教師の値を維持）
                        a_exec = a.copy(); a_exec[:6] = np.random.uniform(-km_e, km_e, size=6)
                    if ORACLE and not any(d > 0.001 for d in disp.values()):
                        if ORACLE_SHADOW:
                            n_veto += int(_oracle_hits(env, np.asarray(a_exec, np.float32).copy(), p0))
                        else:
                            a_exec, _v, _vf = _oracle_pick(env, np.asarray(a_exec, np.float32).copy(), p0)
                            n_veto += _v; n_veto_fail += _vf
                    obs, _, done, _ = env.step(a_exec)
                    for k, v0 in p0.items():
                        c = obs.get(k + "_pos")
                        if c is not None:
                            disp[k] = max(disp[k], float(np.sum(np.abs(np.asarray(c) - v0))))
                    if done:
                        break

                collided = any(d > 0.001 for d in disp.values())
                success = bool(done) and not collided
                # RS-SFT はスコア式（success × (1−collision) × 滑らかさ）で選別したいので、
                # 滑らかさもここで出しておく。採点と同じ compute_sparc を使う。
                ee = np.stack(states)[:, :3]
                from pipeline.total_score import compute_sparc
                sparc = float(compute_sparc(ee, 0.05)) if len(ee) >= 4 else float("nan")
                aj = np.stack(acts)[:, :6]
                jerk = (float(np.sqrt((np.diff(aj, n=3, axis=0) ** 2).mean()) / 0.05 ** 3)
                        if len(aj) >= 4 else float("nan"))
                path = float(np.linalg.norm(np.diff(ee, axis=0), axis=1).sum())
                n_done += 1; n_succ += int(success)
                # ★ 二値化する前の最大変位も残す。
                # 成功エピソードはすべて disp <= 0.001 だが、0.0009 と 0.0001 では危うさが違う。
                # **衝突は採点式の二値ゲート**なので、余裕の大小は「成功同士」を順序付ける
                # 非恣意的な軸になる（滑らかさ指標は互いに 51〜55% しか一致せず軸が恣意的）。
                # 当初これを捨てており、成功同士の DPO に使える唯一の非恣意的な軸を失っていた。
                eps.append({"seed": seed, "success": success, "collided": collided,
                            **({"oracle_veto": int(n_veto), "oracle_veto_fail": int(n_veto_fail)} if ORACLE else {}),
                            "preroll": PREROLL, "ris": ris_e, "kick": [kn_e, kl_e, km_e],
                            "kick_steps": sorted(int(t) for t in kick_at if t < len(acts)),
                            "max_disp": max(disp.values()) if disp else 0.0,
                            "disp_top3": [[k, round(v, 4)] for k, v in sorted(disp.items(), key=lambda kv: -kv[1])[:3]],
                            "steps": len(acts), "sparc": sparc, "jerk": jerk,
                            "path_len": path,
                            **({"home_steps": rep_off, "home_err": home_st.get("err")} if rep_home is not None else {}),
                            "front": front, "wrist": wrist,
                            "state": np.stack(states), "action": np.stack(acts),
                            **({"joint": np.stack(joints)} if joints else {})})
                el = time.time() - t_start
                print(f"[{ti+1}/{len(tasks)}] ep{ep} seed={seed} "
                      f"{'成功' if success else ('衝突' if collided else '失敗')} "
                      f"{len(acts)}步{' kick@' + ','.join(str(t) for t in sorted(kick_at)[::max(1, kl_e)]) if kick_at else ''}"
                      f"{' preroll' + str(PREROLL) if PREROLL else ''} | 累計 {n_done} 本 成功率 {n_succ/n_done*100:.0f}% "
                      f"| {el/n_done:.0f}秒/本", flush=True)
        finally:
            try: env.close()
            except Exception: pass

        if eps:
            np.savez_compressed(
                f_out,
                meta=json.dumps({"task_id": t["task_id"], "category": t["category"],
                                 "instruction": info.language,
                                 **({"instruction_sent": INSTR_MAP[t["task_id"]]} if t["task_id"] in INSTR_MAP else {}),
                                 **({"pos_swap": POS_SWAP[t["task_id"]]} if t["task_id"] in POS_SWAP else {}),
                                 # 収集回。1=広く浅い / 2 以降=深掘り。
                                 # 後からどの回のデータか分けられるように残す
                                 # （ファイル名の接尾辞からも拾えるが、名前に依存させない）
                                 "round": ROUND, "seed0": SEED0, "init_off": INIT_OFF, **MODEL_FP,
                                 **({"obs_sigma": OBS_SIGMA} if OBS_SIGMA > 0 else {}),
                                 **({"replay_src": [Path(REPLAY[t["task_id"]][0]).name, int(REPLAY[t["task_id"]][1])]} if REPLAY is not None else {}),
                                 **({"bon_k": BON_K, "bon_sigma": BON_SIGMA} if BON_K else {}),
                                 # ★ 収集条件の同定（監査 P0-1）。これが無いと
                                 #   pool_oft と pool_pi05 は中身から区別できなかった
                                 "policy_url": POLICY_URL,
                                 "policy_proto": POLICY_PROTO if POLICY_URL else "",
                                 # official はチャンクをサーバが持つ(OFT 8 / π₀.₅ 10)ので "server"
                                 "chunk_exec": "server" if remote is not None else CHUNK_EXEC,
                                 "wiring": WIRING, "rot": sorted(ROT_IDX),
                                 "state_rot": STATE_ROT, "max_steps": MAX_STEPS,
                                 "episodes": [{"seed": e["seed"], "success": e["success"],
                                               "collided": e["collided"], "max_disp": e.get("max_disp"), "steps": e["steps"],
                                               "preroll": e.get("preroll", 0), "ris": e.get("ris", 0), "kick": e.get("kick"), "kick_steps": e.get("kick_steps", []), "disp_top3": e.get("disp_top3"),
                                               "sparc": e["sparc"], "jerk": e["jerk"],
                                               "path_len": e["path_len"],
                                               **({"home_steps": e["home_steps"], "home_err": e["home_err"]} if "home_steps" in e else {}),
                                               **({"oracle_veto": e["oracle_veto"], "oracle_veto_fail": e["oracle_veto_fail"]} if "oracle_veto" in e else {})}
                                              for e in eps]}),
                **({} if NO_IMG else {f"front_{i}": np.frombuffer(b"".join(
                    len(x).to_bytes(4, "little") + x for x in e["front"]), np.uint8)
                   for i, e in enumerate(eps)}),
                **({} if NO_IMG else {f"wrist_{i}": np.frombuffer(b"".join(
                    len(x).to_bytes(4, "little") + x for x in e["wrist"]), np.uint8)
                   for i, e in enumerate(eps)}),
                **{f"state_{i}": e["state"] for i, e in enumerate(eps)},
                **{f"joint_{i}": e["joint"] for i, e in enumerate(eps) if "joint" in e},
                **{f"action_{i}": e["action"] for i, e in enumerate(eps)})
            mb = f_out.stat().st_size / 1e6
            ns = sum(e["success"] for e in eps)
            print(f"  → 保存 {f_out.name[:50]} {mb:.1f}MB 成功 {ns}/{len(eps)}")

    print(f"\n完了: {n_done} 本、成功率 {n_succ/max(n_done,1)*100:.1f}%、"
          f"{time.time()-t_start:.0f} 秒")
    return 0


if __name__ == "__main__":
    sys.exit(main())
