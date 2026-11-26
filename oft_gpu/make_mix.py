#!/usr/bin/env python3
"""学習レッグ用のデータディレクトリ(symlink 集合)と task_meta.json を作る。

レッグ:
  t1 : dpo_data 全部 + pool_pi05 の Light/Background のみ
  t2 : dpo_data 全部 + pool_pi05 の Robot Initial States のみ
       （T2 = Sensor Noise + Camera + Objects Layout + RIS。
         Camera/Noise/Layout は dpo_data の配合が既に持っている。
         RIS の穴(soup 17.5%, π−40pt)を pool_pi05 の RIS 増産分で塞ぐ。
         pool_pi05 の RIS は qpos 摂動下で π が成功した軌跡＝
         LIBERO-plus 著者の2万本に無かった種類のデータ）
  f5 : dpo_data 全部 + pool_pi05 全部（RIS+Light。F5=新プール総蒸留）
  bal: 7 カテゴリを本数で揃える配合（既定 1,500 本/カテゴリ）。
       --cats "Light Conditions,Background Textures,Language Instructions" でカテゴリの
       部分集合だけを均等に採る（Track1 向け t1bal レグ）。選抜規則は同じ。
       ソース(pool_pi05 / pool_oft / pool_t2boost / pool_lp / pool_lp_lang)ごとに
       収集チャンク長が違うので data_bal/ の下を stride 別グループに分ける:
           stride10/  π₀.₅ 産（pool_pi05, pool_t2boost）     PARC_CHUNK_STRIDE=10
           stride8/   OFT 産（pool_oft）                      PARC_CHUNK_STRIDE=8
           human/     人手デモ（pool_lp, pool_lp_lang）       stride 10（境界は無い。密度合わせ）
       各グループに SELECT.json（{file: {episode_idx: 多重度}}）、data_bal/GROUPS.json
       （{group: stride}）を置く。train_oft_sft は GROUPS.json を見つけると
       グループごとに stride を切り替えて iter_samples を回し結合する。
       convert_data.iter_samples は SELECT.json があるとその本数・多重度だけを使い、
       select_episodes（間引き/boost）は掛けない（配合は全部ここで決める）。
       品質: 成功∧非衝突∧非時間切れ(steps>=max_steps を除外、人手デモは対象外)、
             同一(task_id, seed) の重複除去、基タスク(bddl 元タスク)単位で層化して
             jerk 上位 25% を除外（meta に jerk が無い lp は行動列から同じ定義で計算）。
       多様性: 基タスク横断のラウンドロビン + 基タスク上限(--task-cap) +
             同じ task_id 内は init(seed / lerobot index)が離れたものから採る。
       配合表(MIX.md)にカテゴリ×ソース本数・suite 分布・stride 群・基タスク種類数・
       jerk 中央値(前後)・除外内訳を出す。

task_meta.json は {task_id: {suite, category}}。suite は
task_classification.json から（無いタスクは接尾辞を剥いで再引き）、
category は npz meta から取る。convert_data.select_episodes がこれで配合を掛ける。
"""
import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

STRIP = re.compile(r"_light_[^.]*|_table_\d+|_tb_\d+|_add_\d+|_language_\d+"
                   r"|_level\d+_sample\d+|_view_[\d_]+_initstate_\d+(?:_noise_\d+)?$"
                   r"|_noise_\d+$")


def scan(pool: Path, want_cat=None):
    """(file, task_id, category) を列挙。want_cat 指定時はそのカテゴリだけ。"""
    out = []
    for f in sorted(pool.glob("*.npz")):
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception as e:
            print(f"  読めない: {f.name} {type(e).__name__}", file=sys.stderr)
            continue
        cat = m.get("category", "?")
        if want_cat and cat not in want_cat:
            continue
        out.append((f, m["task_id"], cat))
    return out

# ===================== bal レグ =====================
# ソース種別（パスの basename） → (グループ, stride)。
# stride は「そのソースの収集チャンク長」＝(観測, 行動) が整合する境界の周期。
#   π₀.₅ 産 = 10、OFT 産 = 8（oft/RECIPE.md「フレームの取り方」）。
#   人手デモ(lp)は開ループの記録で全フレームが整合するので境界は無い。stride は
#   π 産と同じサンプル密度（約 25 フレーム/エピソード）に合わせるための 10。
SOURCE_GROUP = {"pool_pi05": ("stride10", 10), "pool_t2boost": ("stride10", 10),
                "pool_oft": ("stride8", 8),
                "pool_lp": ("human", 10), "pool_lp_lang": ("human", 10),
                # Runpod 収集(oft_gpu/runpod_collect.sh)。official プロトコルで**サーバ側**が
                # チャンクを持つ: OFT 8 / π₀.₅ 10。名前は chain の POOL 名と一致させること。
                "pool_rp_oft_objects": ("stride8", 8), "pool_rp_oft_camera": ("stride8", 8),
                "pool_rp_oft_noise": ("stride8", 8),
                "pool_rp_pi_objects": ("stride10", 10), "pool_rp_pi_noise": ("stride10", 10),
                # Mac 常時収集(2026-09-14〜、work/mac_collect_alt.sh): OFT=f5rep 27k(chunk 8) / π=finals_pi(chunk 10)
                "pool_mac_t12": ("stride8", 8), "pool_mac_t12_pi": ("stride10", 10),
                # rb 版(09/21〜、mac_collect_alt2.sh): 物差しは id 一致だけ除外し、同じ基タスク×同カテゴリも集める(被覆の穴埋め)
                "pool_mac_t12_rb": ("stride8", 8), "pool_mac_t12_pi_rb": ("stride10", 10),
                # Runpod 09/05〜 の残り(pool_rp/ 配下): f5rep 自己収集は OFT chunk 8、kick 系は π chunk 10
                "pool_self_oft": ("stride8", 8),
                "pool_kick_camera": ("stride10", 10), "pool_kick_noise": ("stride10", 10), "pool_kick_objects": ("stride10", 10),
                "pool_kick_ris": ("stride10", 10), "pool_kick_background": ("stride10", 10),
                # 人手デモの摂動再生(replay_fast.py)と最高速追従の短縮版(servo_teacher.py): 1 step 1 行動で境界なし → human 群
                # ★servo は work/pool_servo_t12/<元プール名> に出るので、basename が衝突しないよう pool_servo_oft / pool_servo_pi に
                #   改名(または symlink)してから渡すこと
                "pool_fast_struct": ("human", 10), "pool_fast_t12": ("human", 10),
                "pool_servo_oft": ("human", 10), "pool_servo_pi": ("human", 10),
                "pool_servo_oft_rb": ("human", 10), "pool_servo_pi_rb": ("human", 10),
                # ★ 09/29: 1mm 選別つきの人手再生。pool_hrep_lp = LIBERO-plus 40 基タスク(未選別の pool_lp の置き換え)、
                #   pool_l90_replay / pool_l90_replay_ol = LIBERO-90(T1/T2 の出題範囲)
                "pool_hrep_lp": ("human", 10), "pool_l90_replay": ("human", 10), "pool_l90_replay_ol": ("human", 10),
                # ★ 09/30: RIS の姿勢(init で消える MountedPanda{N})から人手デモの開始姿勢へ寄せてから再生(replay_fast --ris-approach)
                "pool_l90_ris": ("human", 10), "pool_hrep_ris": ("human", 10),
                # ★ 09/30: 摂動の組み合わせ(照明/背景 × カメラ × ノイズ × RIS)で人手デモを再生(work/make_combo_variants.py)
                "pool_combo_l90": ("human", 10), "pool_combo_lp": ("human", 10),
                # ★ 09/30: 物体位置のずれ(OL 移動型 level 1〜5 と同じ大きさ)で人手デモを曲げて追従(work/shift_replay.py)
                "pool_shift_l90": ("human", 10), "pool_shift_lp": ("human", 10),
                # ★ 09/30: LIBERO-plus の物体配置(追加型 _add_)で人手デモを再生(replay_fast。追加物体は変種の init、元の物体とロボットはデモの値)。
                #   R2 のプールでは LIBERO-plus の 12 基タスクに物体配置のデータが 1 本も無かった(ユーザーの指示)
                "pool_hrep_ol": ("human", 10)}
PI_SOURCES = ("pool_pi05", "pool_t2boost", "pool_rp_pi_objects", "pool_rp_pi_noise", "pool_mac_t12_pi", "pool_mac_t12_pi_rb",
              "pool_kick_camera", "pool_kick_noise", "pool_kick_objects", "pool_kick_ris", "pool_kick_background")
HUMAN_SOURCES = ("pool_lp", "pool_lp_lang", "pool_fast_struct", "pool_fast_t12", "pool_servo_oft", "pool_servo_pi", "pool_servo_oft_rb", "pool_servo_pi_rb",
                 "pool_hrep_lp", "pool_l90_replay", "pool_l90_replay_ol", "pool_l90_ris", "pool_hrep_ris", "pool_combo_l90", "pool_combo_lp", "pool_shift_l90", "pool_shift_lp", "pool_hrep_ol")  # 時間切れの概念が無い
# 公式の 1mm 規則で物差しの配置では誰にも解けない基タスク(ラメキンの上の椀、静止で物が落ちる LIVING_ROOM 系)。
# ★ 09/29: 配合からの除外には使わない(採用エピソードは 1mm 判定を通った = その配置では解けた証拠)。参照用に残す
_EVALCFG = Path(__file__).resolve().parents[1] / "work/evalcfg"
UNSOLVABLE = {l.strip() for f in ("unsolvable_base.txt", "l90_unsolvable_base.txt") if (_EVALCFG / f).exists()
              for l in open(_EVALCFG / f) if l.strip()}
# ★ 09/29 監査: 物差しの task_id(id 一致だけ除外する方針)。古いプール(dpo_data 31 本、t2boost 2 本など)に残っていた
RULER_FILES = ("t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "l90r_cand.txt", "l90r_ol_tasks.txt", "l90b_tasks.txt")
RULER_IDS = {l.strip() for f in RULER_FILES if (_EVALCFG / f).exists() for l in open(_EVALCFG / f) if l.strip()}
# ★ 09/29 監査: register の OL 修正(d66e19c、09/01)より前に集めたプール。Objects Layout の移動型(_level/_moved)は
#   元の init のまま収集された = 摂動の掛かっていない配置に OL の札が付いている(t2boost の F44 と同じ)
PRE_OL_FIX_POOLS = ("dpo_data", "pool_pi05", "pool_oft", "pool_t2boost")
_OL_MOVED = re.compile(r"_level\d+_sample\d+|_moved_")
MIN_STEPS = 20   # ★ 09/30 これ未満で成功した本は開始時点で目標を満たしていた配置(動作が無い)
HUMAN_MAX_STEPS = 300   # ★ 09/29 監査: 本選の上限。人手デモも 300 step を超えるものは採らない(時間切れの長さを教えない)
MAX_DISP = 0.0   # >0 なら「非対象物の最大変位(m)がこれ以下」の本だけ採る(衝突の余裕。R2 実験 3)
# ★ 10/29 >=0 なら物差しの課題も学習に入れ、物差しと同じ初期状態だけを除く(--ruler-init-min)。-1 は従来どおり課題ごと除く
RULER_INIT_MIN = -1
CATS = ["Robot Initial States", "Light Conditions", "Background Textures",
        "Camera Viewpoints", "Sensor Noise", "Objects Layout", "Language Instructions",
        "Composite"]   # ★ 09/30 摂動の組み合わせ(新 T3「未知ドメイン」の候補。配布設定の enable_composition)
SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial", "libero_90")
# カテゴリごとに使うソース（教師の優先。ユーザー指示 2026-09-05）。
#   RIS は π 教師だけ（OFT 自身の RIS 66 本は使わない）。Light は π + lp。
#   Background/Camera/Sensor は lp + OFT 自身 + t2boost。Objects は t2boost + OFT（薄い。再収集予定）。
#   Language は make_lang_pool の複製 + OFT 自身の Language。
CAT_SOURCES = {
    "Robot Initial States": ("pool_pi05", "pool_l90_ris", "pool_hrep_ris"),   # ★ 09/30 人手デモの寄せ+再生(ユーザーの指示)
    "Composite": ("pool_combo_l90", "pool_combo_lp"),   # ★ 09/30 摂動の組み合わせの人手再生(ユーザーの指示)
    # ★ 09/29: 未選別の pool_lp を外し、1mm 選別つきの再生 pool_hrep_lp と LIBERO-90 の再生に置き換えた(ユーザー判断)。
    #   戻すときは R2_USE_LP=1(下で pool_lp を足し直す)
    "Light Conditions": ("pool_pi05", "pool_hrep_lp", "pool_l90_replay"),
    "Background Textures": ("pool_hrep_lp", "pool_l90_replay", "pool_oft", "pool_t2boost"),
    "Camera Viewpoints": ("pool_hrep_lp", "pool_l90_replay", "pool_oft", "pool_t2boost", "pool_rp_oft_camera"),
    "Sensor Noise": ("pool_hrep_lp", "pool_l90_replay", "pool_oft", "pool_t2boost", "pool_rp_oft_noise", "pool_rp_pi_noise"),
    # Objects: pool_t2boost の Objects 63 ファイルはベース init で無効(F44)。Runpod 再収集を正とする
    "Objects Layout": ("pool_t2boost", "pool_oft", "pool_rp_oft_objects", "pool_rp_pi_objects", "pool_l90_replay_ol", "pool_shift_l90", "pool_shift_lp", "pool_hrep_ol"),
    "Language Instructions": ("pool_lp_lang", "pool_oft"),
}
import os as _os
if _os.environ.get("R2_USE_LP") == "1":
    for _c in ("Light Conditions", "Background Textures", "Camera Viewpoints", "Sensor Noise"):
        CAT_SOURCES[_c] = CAT_SOURCES[_c] + ("pool_lp",)
# R2(2026-09-18): Mac 収集・人手再生・短縮版・Runpod 残りは全カテゴリを持つ(どれを使うかはレッグの --sources で決める)。
#   kick 系はカテゴリ専用。RIS も OFT 産を許す(教師 × カテゴリの 2×2 実験のため)。
_R2_ALLCAT = ("pool_mac_t12", "pool_mac_t12_pi", "pool_servo_oft", "pool_servo_pi", "pool_fast_struct", "pool_fast_t12", "pool_self_oft",
              "pool_mac_t12_rb", "pool_mac_t12_pi_rb", "pool_servo_oft_rb", "pool_servo_pi_rb")
_R2_CAT = {"Camera Viewpoints": ("pool_kick_camera",), "Sensor Noise": ("pool_kick_noise",), "Objects Layout": ("pool_kick_objects",),
           "Robot Initial States": ("pool_kick_ris", "pool_oft"), "Background Textures": ("pool_kick_background",)}
for _c in CAT_SOURCES:
    CAT_SOURCES[_c] = tuple(dict.fromkeys(CAT_SOURCES[_c] + _R2_ALLCAT + _R2_CAT.get(_c, ())))
DT = 0.05   # 20Hz。collect_dpo.py の jerk と同じ定義にする


def jerk_of(actions: np.ndarray) -> float:
    """collect_dpo.py と同じ: 行動 0..5 次元の 3 階差 RMS / dt^3。"""
    aj = np.asarray(actions, dtype=np.float64)[:, :6]
    if len(aj) < 4:
        return float("nan")
    return float(np.sqrt((np.diff(aj, n=3, axis=0) ** 2).mean()) / DT ** 3)


def base_task_of(task_id: str, stems: list) -> str:
    """bddl の基タスク名。lp_ 接頭辞を剥ぎ、既知の基タスク名の最長前方一致で決める。"""
    t = task_id[3:] if task_id.startswith("lp_") else task_id
    for st in stems:                    # stems は長い順
        if t.startswith(st):
            return st
    return STRIP.sub("", t)


_STEM_SET: set = set()   # ★ 09/30 LIBERO-plus の基タスク名(これに無い基タスク = LIBERO-90)
_SEEN_ACT: set = set()   # ★ 09/28: (task_id, 行動列の sha1)。プールをまたぐ同一軌道(同じ教師×同じ seed の決定的な複製)を落とす


def scan_episodes(pool: Path, src: str, suite_of: dict, stems: list, jerk_cache: dict, excl: Counter):
    """成功 ∧ 非衝突 ∧ 非時間切れ のエピソードを列挙し、(task_id, seed) の重複を除く。

    jerk は meta にあればそれを、無ければ（人手デモ）行動列から同じ定義で計算して cache に残す。
    """
    out, seen = [], set()
    for f in sorted(pool.glob("*.npz")):
        try:
            d = np.load(f, allow_pickle=True)
            m = json.loads(str(d["meta"]))
        except Exception as e:
            print(f"  読めない: {f.name} {type(e).__name__}", file=sys.stderr)
            continue
        tid = m["task_id"]
        # ★ 09/29: 「解けない基タスク」の除外は撤回。1mm 判定を通った採用エピソードは、その配置では衝突なしに解けた証拠
        #   (pool_fast_struct に 1,400 本)。1mm 未確認のデータ(pool_lp・配布データ)は配合に入れないことで対処する
        sp_file = m.get("speed")
        if sp_file is not None and abs(float(sp_file) - 1.0) > 1e-6:
            excl[(src, "servo(speed≠1)")] += len(m.get("episodes", []))
            continue
        # ★ 10/29 ユーザーの指示: 物差しのために課題を学習から抜かない(T3 の 10/07・10/19 と同じ方針)。
        #   重なりは課題でなく初期状態で避ける。collect_dpo の init は seed で変わらず init[init_off + ep](物差しは init 0〜3)
        #   → --ruler-init-min N のとき、物差しの課題は init_off >= N で集めたファイルだけ採る(init_off の無い古いファイルは除く)
        if tid in RULER_IDS and not (RULER_INIT_MIN >= 0 and int(m.get("init_off") or 0) >= RULER_INIT_MIN):
            excl[(src, "物差しの id" if RULER_INIT_MIN < 0 else f"物差しの id(init {RULER_INIT_MIN} 未満)")] += len(m.get("episodes", []))
            continue
        # ★ 09/30 長い静止(150 step)の後で再生した本 = 静止で壊れる LIBERO-90 の 12 タスク(gap_chain / par_chain の A1)。
        #   1mm の基準が長い静止の後(採点は 10 step 後)で、弾けた物体の位置も採点の場面と違いうる。採点が同じ初期状態なら
        #   静止で衝突して誰にも解けず、直してあれば場面が食い違う = どちらでも得が無い(ユーザーの指示)→ 配合に入れない
        if int(m.get("settle") or 10) > 10:
            excl[(src, f"長い静止({m.get('settle')} step)の後の再生")] += len(m.get("episodes", []))
            continue
        if src in PRE_OL_FIX_POOLS and m.get("category") == "Objects Layout" and _OL_MOVED.search(tid):
            excl[(src, "OL 移動型(09/01 修正前 = 元の init)")] += len(m.get("episodes", []))
            continue
        su = m.get("suite") or suite_of.get(tid) or suite_of.get(STRIP.sub("", tid)) or "libero_10"
        max_steps = int(m.get("max_steps") or 300)
        for i, e in enumerate(m["episodes"]):
            if not e.get("success"):
                excl[(src, "失敗")] += 1
                continue
            if e.get("collided"):
                excl[(src, "衝突")] += 1
                continue
            if f"action_{i}" not in d.files:
                excl[(src, "行動列なし")] += 1
                continue
            act = d[f"action_{i}"]
            # ★ 09/30: 長さは meta の steps だけでなく行動列の実長でも見る(steps が無いと 0 扱いで 300 step 判定を素通りしていた)
            n_steps = max(int(e.get("steps") or 0), len(act))
            if src not in HUMAN_SOURCES and n_steps >= max_steps:
                excl[(src, f"時間切れ(steps>={max_steps})")] += 1
                continue
            if src in HUMAN_SOURCES and n_steps > HUMAN_MAX_STEPS:
                excl[(src, f"人手デモが {HUMAN_MAX_STEPS} step 超")] += 1
                continue
            # ★ 09/30(ユーザーの指示): 開始時点で既に目標を満たしていて 1 step で成功した本
            #   (物体追加・物体ずらしで対象が目標の中に置かれた配置。全プール 7 万本中 2 本)は動作を教えず「何もしない」を教える
            if n_steps < MIN_STEPS:
                excl[(src, f"{MIN_STEPS} step 未満(開始時点で成功)")] += 1
                continue
            if src not in HUMAN_SOURCES and n_steps >= 300:   # ★ 09/29: 予選期(600 step)のプールは meta の max_steps が 300 でない
                excl[(src, "300 step 以上(本選の上限)")] += 1
                continue
            if MAX_DISP > 0 and e.get("max_disp") is not None and float(e["max_disp"]) > MAX_DISP:
                excl[(src, f"余裕なし(max_disp>{MAX_DISP})")] += 1
                continue
            # 人手再生/短縮版は同じ init(seed)から速度違い・追従違いの別軌跡を作るのでファイル名も鍵に入れる
            key = (tid, e.get("seed"), f.name) if src in HUMAN_SOURCES else (tid, e.get("seed"))
            if key in seen:            # 同じ init の複製（round 違いなど）は避ける
                excl[(src, "同一(task,seed)重複")] += 1
                continue
            seen.add(key)
            # ★ 09/28: Mac の t12 と t12_rb は picker の dedupe 不良で同じ (task, seed) を両方に持っていた
            #   (OFT 140 本がビット一致、うち成功 88 本)。(task, seed) の鍵はソース内だけなので内容で全ソース横断に落とす
            # ★ 09/30: 鍵は (task_id, 行動列)。行動列だけだと、人手デモの再生(同じデモを照明/背景/カメラ/ノイズ/物体追加の
            #   別場面で再生 = 行動は同一・画像は別)を「同一軌道」として落としていた(pool_hrep_lp 1,963 本中 1,328、
            #   pool_l90_replay_ol 1,707 本中 1,150)。本来の標的(同じ task×seed の複製)は task_id が同じなので引き続き落ちる
            ah = (tid, hashlib.sha1(np.ascontiguousarray(act).tobytes()).hexdigest())
            if ah in _SEEN_ACT:
                excl[(src, "同一軌道(他ソース重複)")] += 1
                continue
            _SEEN_ACT.add(ah)
            j = e.get("jerk")
            if j is None or (isinstance(j, float) and j != j):
                # ★ 09/30: 鍵は行動列の sha1(jerk は行動列だけで決まる)。以前の「ファイル名:番号」はプールをまたいで同名のファイル
                #   (人手再生の pool_fast_* × pool_hrep_lp など 149 個、中身は別)に先に読んだ方の jerk を使い回していた
                ck = f"a:{ah[1]}"
                if ck not in jerk_cache:
                    jerk_cache[ck] = jerk_of(act)
                j = jerk_cache[ck]
            _b = base_task_of(tid, stems)
            out.append({"src": src, "file": f, "idx": i, "task": tid, "cat": m.get("category", "?"),
                        "suite": su, "seed": e.get("seed", i), "jerk": float(j),
                        "base": _b, "l90": _b not in _STEM_SET,   # ★ 09/30 LIBERO-90(LIBERO-plus の基タスク名に無い)
                        "mode": approach_mode(act),   # ★ 09/30 r2mode 用の接近の向き
                        "straight": approach_straightness(act),   # ★ 10/02 r2uni 用の接近のまっすぐさ
                        "init": e.get("lerobot_episode_index", e.get("seed", i))})
    return out


MODE_CATS_DEFAULT = "Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise|Language Instructions"


def approach_mode(act, win: int = 20, vr: float = 0.25) -> str:
    """★ 09/30 r2mode: 把持直前 win step の並進(行動列、基準座標系)の水平の向き。
    None = 掴まない/判定できない、"V" = ほぼ真上から(水平成分が鉛直の vr 倍未満)、"0"〜"7" = 45° 刻みの水平方位(0 が +x)。
    窓と閾値は Mac の実測で決めた(09/30): 10 step・真上を 1 つの山として数えると、OFT 自身の収集(決定的)でも 48% の基タスクが
    「2 山」になり 19% を落とす = 場面の違い(物体の位置)を山と誤認する。20 step・真上は中立にすると OFT 自身 1%、人手 4〜8%。"""
    a = np.asarray(act, np.float64)
    if a.ndim != 2 or a.shape[1] < 7:
        return None
    close = np.nonzero(a[:, 6] > 0)[0]
    if len(close) == 0 or close[0] < win + 2:
        return None
    g = int(close[0]); d = a[g - win:g, :3].sum(0)
    h = float(np.hypot(d[0], d[1]))
    if h < 1e-6 or h < vr * abs(d[2]):
        return "V"
    return str(int(np.floor((np.degrees(np.arctan2(d[1], d[0])) + 22.5) / 45)) % 8)


def approach_straightness(act):
    """★ 10/02 r2uni(ユーザーの指示)。
    最初にグリッパを閉じるまでの並進(行動列、基準座標系)の「まっすぐさ」= |Σa| / Σ|a|(0〜1)。一度戻ってから向かう(RIS の寄せ+再生)・
    行ったり来たり・迷って止まる本は小さくなる。掴まない本・掴みが早すぎる本は None(判定しない)。出どころは見ない。"""
    a = np.asarray(act, np.float64)
    if a.ndim != 2 or a.shape[1] < 7:
        return None
    close = np.nonzero(a[:, 6] > 0)[0]
    if len(close) == 0 or close[0] < 10:
        return None
    t = a[: int(close[0]), :3]
    L = float(np.linalg.norm(t, axis=1).sum())
    return float(np.linalg.norm(t.sum(0)) / L) if L > 1e-6 else None


def drop_detour(cands: list, frac: float, excl: Counter, min_n: int = 6) -> list:
    """★ 10/02 r2uni: カテゴリ × 基タスクごと(出どころをまたいでまとめる)に、まっすぐさの低い下位 frac を落とす。
    層の中で比べるので、もともと回り込みが要るタスク(引き出し・電子レンジ)が丸ごと消えることはない。判定できない本・小さい層はそのまま。"""
    strata = {}
    for r in cands:
        if r.get("straight") is not None:
            strata.setdefault((r["cat"], r["base"]), []).append(r)
    drop = set()
    for key, rs in strata.items():
        if len(rs) < min_n:
            continue
        rs = sorted(rs, key=lambda r: (r["straight"], r["task"], r["seed"]))
        for r in rs[: int(len(rs) * frac)]:
            drop.add(id(r)); excl[(r["src"], f"r2uni: まっすぐさ下位{frac:.0%}(カテゴリ×基タスク層化)")] += 1
    return [r for r in cands if id(r) not in drop]


def mode_major(recs: list, cats: set, excl: Counter, min_n: int = 6) -> list:
    """★ 09/30 r2mode(ユーザーの指示、計画は 09/19 parc2026-mode-mixing-audit)。
    OFT(L1 回帰)は同じ場面の複数の解き方を平均して迷う。基タスクごとに対象カテゴリの候補(全ソース・対象カテゴリをまとめる
    = 同じ配置の場面)で水平の接近の向きの多数派を決め、多数派のビンと両隣(= ±67.5°、隣のビンへの割れは同じ山の広がり)の外、
    つまり向きが 90° 以上違う本を落とす。真上から(V)・掴まない本(None)・6 本未満の基タスクはそのまま。
    RIS / 物体配置は init が違い、向きの違いが場面の差でもあるので既定では対象外(MODE_CATS_DEFAULT)。"""
    groups = {}
    for r in recs:
        if r["cat"] in cats and r.get("mode") not in (None, "V"):
            groups.setdefault(r["base"], []).append(r)
    drop = set(); n_base = 0
    for b, rs in groups.items():
        if len(rs) < min_n:
            continue
        top = int(Counter(r["mode"] for r in rs).most_common(1)[0][0])
        keep = {str((top + k) % 8) for k in (-1, 0, 1)}
        out = [r for r in rs if r["mode"] not in keep]
        n_base += bool(out)
        for r in out:
            drop.add(id(r)); excl[(r["src"], "r2mode: 向きが多数派と 90°以上違う")] += 1
    by_cat = Counter(r["cat"] for r in recs if id(r) in drop)
    n_tgt = sum(1 for r in recs if r["cat"] in cats)
    print(f"★ r2mode: 対象 {n_tgt} 本・{len(groups)} 基タスクのうち {n_base} 基タスクで {len(drop)} 本を落とした "
          + ", ".join(f"{c[:10]} {n}" for c, n in sorted(by_cat.items())), flush=True)
    return [r for r in recs if id(r) not in drop]


def drop_jerky(cands: list, frac: float, excl: Counter):
    """元タスク（ソース×カテゴリ×基タスク）ごとに層化し、jerk の大きい上位 frac を落とす。
    タスクをまたいで一律に切ると難しいタスクが丸ごと消える（過去の罠）。"""
    strata = {}
    for r in cands:
        strata.setdefault((r["src"], r["cat"], r["base"]), []).append(r)
    keep = []
    for key, rs in strata.items():
        rs = sorted(rs, key=lambda r: (r["jerk"] if r["jerk"] == r["jerk"] else float("inf"),
                                       r["task"], r["seed"]))
        n_keep = max(1, int(np.ceil(len(rs) * (1 - frac))))
        keep += rs[:n_keep]
        excl[(key[0], f"jerk 上位{frac:.0%}(基タスク層化)")] += len(rs) - n_keep
    return keep


def spread_order(rs: list):
    """同じ task_id 内で init(seed / lerobot index) が離れたものから先に採る順序。
    昇順に並べた列を「中央→1/4→3/4→…」の二分順で回す（先頭 n 本が常に全域に散る）。"""
    rs = sorted(rs, key=lambda r: (r["init"], r["seed"]))
    n = len(rs)
    if n <= 2:
        return rs
    order, queue, seen = [], [(0, n - 1)], set()
    while queue:
        lo, hi = queue.pop(0)
        mid = (lo + hi) // 2
        if mid not in seen:
            seen.add(mid); order.append(rs[mid])
        if lo < mid:
            queue.append((lo, mid - 1))
        if mid < hi:
            queue.append((mid + 1, hi))
    for r in rs:
        if id(r) not in {id(x) for x in order}:
            order.append(r)
    return order


def pick_category(cands: list, cap: int, task_cap: int, max_dup: int, damp_l10: float, l90_share=None):
    """1 カテゴリの選抜。返り値は ([(record, 多重度)], task_cap_used)。

    順序: 基タスク横断のラウンドロビン（各基タスクの j 本目を rank=(j+1)/w で並べる）。
      基タスク内は task_id（摂動の instance＝init 違い）を回し、同じ task_id 内は
      init/seed が離れたものから（spread_order）。→ 少数タスク・同じ init に偏らない。
      w は π 産 libero_10 だけ damp_l10（RECIPE「libero_10 を 0.5 倍」をカテゴリ本数を
      崩さない形＝抽出順の重みとして踏襲）。lp/OFT 産の libero_10 は OFT 自身の学習分布なので
      下げない。
    基タスク上限 task_cap（0=自動: max(2*ceil(cap/基タスク数), 10)）で切る。
    上限超過: 先頭 cap 本。
    上限未達: 全部使い、cap に届くよう複製で重み付け（トレーナーはフレーム一様抽出なので
      エピソード複製＝重み）。max_dup>0 で倍率を頭打ち。
    ★ 09/30 l90_share(ユーザーの指示): LIBERO-plus は LIBERO-90 を抜いたときと
      まったく同じ規則で選び(上限・基タスク上限も同じ)、LIBERO-90 はその本数 × s/(1−s) までを基タスクを回る順に足す。
      0 なら LIBERO-90 を外す。None は従来どおり(LIBERO-90 も同じ重みで回る = 77 基タスクで 6 割を占める)。
      → r2main(s=0.25)と r2no90(s=0)の差は「LIBERO-90 を足したか」だけになる。
    """
    if l90_share is not None:
        lp = [r for r in cands if not r.get("l90")]
        if 0 < l90_share < 1:
            p_lp, tc = pick_category(lp, cap, task_cap, max_dup, damp_l10, None)
            n_lp = sum(k for _, k in p_lp)
            lim = int(l90_share / (1 - l90_share) * n_lp)
            l9 = [r for r in cands if r.get("l90")]
            p_90 = pick_category(l9, lim, 0, 1, damp_l10, None)[0] if (l9 and lim > 0) else []
            return p_lp + p_90, tc
        cands = lp
    if not cands:
        return [], task_cap
    by_base = {}
    for r in cands:
        by_base.setdefault(r["base"], {}).setdefault((r["src"], r["task"]), []).append(r)
    if task_cap <= 0:
        task_cap = max(2 * int(np.ceil(cap / len(by_base))), 10)
    ranked = []
    for base, variants in sorted(by_base.items()):
        # task_id（instance）を回しながら 1 本ずつ → 基タスク内の init 多様性を先に確保
        cols = [spread_order(v) for _k, v in sorted(variants.items())]
        seq = []
        for j in range(max(len(c) for c in cols)):
            for c in cols:
                if j < len(c):
                    seq.append(c[j])
        seq = seq[:task_cap]
        for j, r in enumerate(seq):
            w = damp_l10 if (r["src"] in PI_SOURCES and r["suite"] == "libero_10") else 1.0
            ranked.append(((j + 1) / max(w, 1e-9), base, j, r))
    ranked.sort(key=lambda t: (t[0], t[1], t[2]))
    picks = [t[3] for t in ranked[:cap]]
    n = len(picks)
    if n == 0:
        return [], task_cap
    if n >= cap:
        return [(r, 1) for r in picks], task_cap
    base_m, rem = divmod(cap, n)
    if max_dup > 0 and base_m >= max_dup:
        base_m, rem = max_dup, 0
    # 余りはランク順（＝タスクを回る順）に 1 本ずつ
    return [(r, base_m + (1 if k < rem else 0)) for k, r in enumerate(picks)], task_cap


def parse_cats(spec: str):
    """--cats "A,B,C" → CATS の順に並べた部分集合。空なら全カテゴリ。未知名は None(エラー)。"""
    if not spec or not spec.strip():
        return list(CATS)
    want = [c.strip() for c in spec.split(",") if c.strip()]
    bad = [c for c in want if c not in CATS]
    if bad:
        print(f"★ --cats に未知のカテゴリ: {bad}（{CATS} のどれかに）", file=sys.stderr)
        return None
    return [c for c in CATS if c in set(want)]


def mix_bal(a) -> int:
    from collections import defaultdict
    # ★ 09/30(点検): 物差しの一覧が 1 つでも無いと、その物差しの id が黙って学習に入る(kit に work/evalcfg が無い・名前違いなど)
    miss = [f for f in RULER_FILES if not (_EVALCFG / f).is_file() or not (_EVALCFG / f).stat().st_size]
    if miss:
        print(f"★ 物差しの一覧が無い・空: {miss}({_EVALCFG})。物差しの id を除けないので止める", file=sys.stderr)
        return 1
    tc = json.load(open(a.tc))
    suite_of = {t["name"]: sk for sk, ts in tc.items() for t in ts}
    # 基タスク名: task_classification の名前から摂動接尾辞を剥いだ集合 + lp の src_task
    stems = set(STRIP.sub("", n) for n in suite_of)
    pools = {}
    for p in [x for x in a.sources.split(",") if x.strip()]:
        pp = Path(p.strip())
        # ★ 10/28 R3: 評価レーン(oft_gpu/r3_pi.sh)が作る π 自身の練習データ h3_<方策>_r<回> は名前が回ごとに変わる
        #   → π 産(サーバ側チャンク 10)・全カテゴリとしてその場で登録する(白リスト外で落ちないように)
        if pp.name.startswith("h3_") and pp.name not in SOURCE_GROUP:
            global PI_SOURCES
            SOURCE_GROUP[pp.name] = ("stride10", 10); PI_SOURCES = PI_SOURCES + (pp.name,)
            for _c in CAT_SOURCES:
                CAT_SOURCES[_c] = CAT_SOURCES[_c] + (pp.name,)
        # ★ 10/29 R3: 平均化 OFT のデータ作り(oft_gpu/r3_datagen.sh)の出力 dgte_<…>(r3gen の下、課題を選んだ写しも同じ接頭辞)。
        #   OFT 産・全カテゴリとしてその場で登録する。毎 step 推論の平均化なので境界のずれは無く、stride は OFT 産と同じ 8
        # ★ 10/30 先生の穴埋め(oft_gpu/r3_build_fill.py の出力 tfill_<…>、平均化 OFT の失敗から引き継いだ通しの手本)も同じ扱い
        # ★ 10/30 15:5x R1+gvSS の手本集め(dggv_<…>・dggv90_<…>、8 step ごと + GROOVE)も同じ扱い
        # ★ 10/30 夜 手本の移植(oft_gpu/r3_transplant.py の出力 tpl<…>、上の手本の行動列を兄弟の変種で再生したもの)も同じ扱い
        # ★ 10/30 夜 最短路の先生(work/teacher/moka_direct.py → mokad_<…>、pp_direct.py → ppd_<…>)も同じ扱い
        if (pp.name.startswith("dgte_") or pp.name.startswith("tfill_") or pp.name.startswith("dggv") or pp.name.startswith("tpl")
                or pp.name.startswith("mokad") or pp.name.startswith("ppd")) and pp.name not in SOURCE_GROUP:
            SOURCE_GROUP[pp.name] = ("stride8", 8)
            for _c in CAT_SOURCES:
                CAT_SOURCES[_c] = CAT_SOURCES[_c] + (pp.name,)
        if pp.name not in SOURCE_GROUP:
            print(f"★ 未知のソース種別: {pp.name}（{sorted(SOURCE_GROUP)} のどれかに）", file=sys.stderr)
            return 1
        pools[pp.name] = pp
    if a.lang_pool:
        pools["pool_lp_lang"] = Path(a.lang_pool)
    for src in ("pool_lp", "pool_lp_lang"):
        if src in pools and pools[src].is_dir():
            for f in list(pools[src].glob("*_clean.npz"))[:200]:
                stems.add(json.loads(str(np.load(f, allow_pickle=True)["meta"])).get("src_task", ""))
    stems = sorted((x for x in stems if x), key=len, reverse=True)
    _STEM_SET.clear(); _STEM_SET.update(stems)

    jc_path = Path(a.jerk_cache) if a.jerk_cache else None
    jerk_cache = json.load(open(jc_path)) if jc_path and jc_path.is_file() else {}
    n_jc0 = len(jerk_cache)
    excl = Counter()
    recs = []
    for src, pp in pools.items():
        if not pp.is_dir():
            print(f"  ({src} 無し: {pp} → 飛ばす)", flush=True)
            continue
        rs = scan_episodes(pp, src, suite_of, stems, jerk_cache, excl)
        print(f"  {src:<13} {len(rs):>6} 本（成功∧非衝突∧非時間切れ、重複除去後）", flush=True)
        recs += rs
    if jc_path and len(jerk_cache) > n_jc0:
        jc_path.write_text(json.dumps(jerk_cache))
        print(f"  jerk を {len(jerk_cache)-n_jc0} 本計算して {jc_path} に保存", flush=True)

    if a.exclude_eps:
        _ex = {(s_, n_, int(i_)) for s_, n_, i_ in json.load(open(a.exclude_eps))}
        _n0 = len(recs)
        for r in recs:
            if (r["src"], Path(r["file"]).name, int(r["idx"])) in _ex:
                excl[(r["src"], "除外リスト(--exclude-eps)")] += 1
        recs = [r for r in recs if (r["src"], Path(r["file"]).name, int(r["idx"])) not in _ex]
        print(f"  除外リスト {a.exclude_eps}: {len(_ex)} 件中 {_n0 - len(recs)} 本を落とした", flush=True)
    cats = parse_cats(a.cats)
    if cats is None:
        return 1
    if a.mode_major:
        recs = mode_major(recs, {c.strip() for c in a.mode_major.split("|") if c.strip()}, excl)
    picked, jerk_before, task_caps, cands_by = {}, {}, {}, {}
    # ★ 09/30(点検): カテゴリで使わない本(LIBERO-90 の Clean、白リスト外のソース×カテゴリ、--cats 外)も除外表に数える(以前は表に出ずに消えていた)
    for r in recs:
        if r["cat"] not in cats:
            excl[(r["src"], f"カテゴリ {r['cat']} は使わない(--cats 外)")] += 1
        elif r["src"] not in CAT_SOURCES[r["cat"]]:
            excl[(r["src"], f"{r['cat']} の白リスト外")] += 1
    for cat in cats:
        cands = [r for r in recs if r["cat"] == cat and r["src"] in CAT_SOURCES[cat] and r["src"] in pools]
        jerk_before[cat] = np.array([r["jerk"] for r in cands], float)
        if a.detour_drop > 0:
            _st = {}
            for r in cands:
                if r.get("straight") is not None: _st.setdefault(r["src"], []).append(r["straight"])
            print(f"  r2uni {cat[:10]}: まっすぐさの中央 " + " ".join(f"{k.replace('pool_', '')}:{np.median(v):.2f}" for k, v in sorted(_st.items())), flush=True)
            cands = drop_detour(cands, a.detour_drop, excl)
        cands_by[cat] = drop_jerky(cands, a.jerk_drop, excl) if a.jerk_drop > 0 else cands
    if a.cap_min_excl:
        # ★ 均等配合(09/25 ユーザーの指示): 基タスク上限を掛けた後の本数が最少のカテゴリに全カテゴリを揃える。
        #   採点外(Language)は最少の計算から除く(自身は少ないままで良い)。複製はしない(max_dup と同じ思想)。
        exc = {c.strip() for c in a.cap_min_excl.split("|") if c.strip()}
        avail = {cat: len(pick_category(cands_by[cat], 10**9, a.task_cap or 400, a.max_dup, a.damp_l10, 0 if a.l90_share is not None else None)[0]) for cat in cats}   # 上限の見積もりは 400/基タスクで(task_cap=0 の自動は cap 確定後に効く)
        pool_min = [n for cat, n in avail.items() if cat not in exc and n > 0]
        cap_eff = min([a.cap] + pool_min) if pool_min else a.cap
        print("★ 均等配合: 基タスク上限後の本数 " + ", ".join(f"{c[:10]} {n}" for c, n in avail.items()) + f" → cap={cap_eff}", flush=True)
        a.cap = cap_eff
    caps = {}
    if a.cat_share:
        # ★ 10/01 r2r1mix(ユーザーの指示→ R1 の配合比): 比率 × 総数。総数は「どのカテゴリも手持ちを超えない」最大
        ab = {"ris": "Robot Initial States", "light": "Light Conditions", "bg": "Background Textures", "cam": "Camera Viewpoints",
              "noise": "Sensor Noise", "ol": "Objects Layout", "lang": "Language Instructions"}
        share = {ab[k.strip()]: float(v) for k, v in (x.split("=") for x in a.cat_share.split(",") if x.strip())}
        avail = {cat: len(pick_category(cands_by[cat], 10**9, a.task_cap or 400, a.max_dup, a.damp_l10, 0 if a.l90_share is not None else None)[0]) for cat in cats}
        tot = min(avail[c] / share[c] for c in share if c in cats and share[c] > 0)
        if a.total > 0 and tot > a.total:
            print(f"★ 総数を {int(tot)} → {a.total} に抑える(--total、R1 と同じく少なく濃く)", flush=True)
            tot = a.total
        caps = {c: int(tot * share.get(c, 0.0)) for c in cats}
        print("★ 比率で配合: 手持ち " + ", ".join(f"{c[:10]} {avail[c]}" for c in cats) + f" → 総数 {int(tot)}、上限 " + ", ".join(f"{c[:10]} {caps[c]}" for c in cats), flush=True)
    for cat in cats:
        _cap = int(round(a.cap * a.ris_mult)) if cat == "Robot Initial States" else a.cap   # ★ 10/01 r2ris
        if caps: _cap = caps[cat]
        if _cap <= 0: picked[cat], task_caps[cat] = [], 0; continue
        picked[cat], task_caps[cat] = pick_category(cands_by[cat], _cap, a.task_cap, a.max_dup, a.damp_l10, a.l90_share)
    l90s = {cat: (sum(k for r, k in picked[cat] if r.get('l90')), sum(k for _, k in picked[cat])) for cat in cats}
    print('LIBERO-90 の取り分(重み付き): ' + ', '.join(f"{c[:10]} {a_}/{b_}={a_ / b_ * 100:.0f}%" for c, (a_, b_) in l90s.items() if b_), flush=True)

    # ---- 配合表 ----
    srcs = [s for s in SOURCE_GROUP if s in pools]
    lines = [f"# data_bal 配合表（cap={a.cap} / task_cap={a.task_cap or '自動'} / jerk_drop={a.jerk_drop} "
             f"/ max_dup={a.max_dup or '∞'} / damp_l10={a.damp_l10}）", "",
             f"cats（{len(cats)}/{len(CATS)} カテゴリ）: " + ", ".join(cats)
             + ("" if len(cats) == len(CATS) else "  ← --cats で部分集合。他カテゴリは 0 本"), "",
             "## カテゴリ × ソース（一意本数。括弧は複製込みの重み付き本数）", "",
             "| カテゴリ | " + " | ".join(srcs) + " | 一意 | 重み付き | 基タスク種類 | 上限/基タスク | 扱い |",
             "|---|" + "---|" * (len(srcs) + 5)]
    tot_u = tot_w = 0
    for cat in cats:
        rows = picked[cat]
        u = Counter(); w = Counter()
        for r, m in rows:
            u[r["src"]] += 1; w[r["src"]] += m
        nu, nw = sum(u.values()), sum(w.values())
        tot_u += nu; tot_w += nw
        nb = len({r["base"] for r, _ in rows})
        if nu == 0:
            how = "★ 0 本"
        elif nw < a.cap:
            how = f"未達（×{nw/max(nu,1):.1f} 複製で {nw}、max_dup で頭打ち）"
        elif nu < a.cap:
            how = f"未達 → ×{nw/nu:.2f} 複製で {a.cap} に揃えた"
        else:
            how = "上限で抽出"
        lines.append(f"| {cat} | " + " | ".join(
            (f"{u[s]}" if u[s] == w[s] else f"{u[s]} ({w[s]})") for s in srcs)
            + f" | {nu} | {nw} | {nb} | {task_caps[cat]} | {how} |")
    lines.append("| **合計** | " + " | ".join("" for _ in srcs) + f" | **{tot_u}** | **{tot_w}** | | | |")
    su = Counter(); suw = Counter(); grp = Counter(); grpw = Counter()
    base_by_src = defaultdict(set); base_all = set()
    for cat in cats:
        for r, m in picked[cat]:
            su[r["suite"]] += 1; suw[r["suite"]] += m
            g = SOURCE_GROUP[r["src"]][0]; grp[g] += 1; grpw[g] += m
            base_by_src[r["src"]].add(r["base"]); base_all.add(r["base"])
    lines += ["", "## suite 分布（一意 / 重み付き）", ""]
    for k in SUITES:
        lines.append(f"- {k:<15} {su[k]:>5} / {suw[k]:>5}")
    lines += ["", "## stride ごとの変換グループ（一意 / 重み付き）", ""]
    for g, st in (("stride10", 10), ("stride8", 8), ("human", 10)):
        lines.append(f"- {g:<9} stride={st:<3} {grp[g]:>5} / {grpw[g]:>5}")
    lines += ["", f"## 元タスク（基タスク）種類数: 全体 {len(base_all)}", ""]
    for s_ in srcs:
        lines.append(f"- {s_:<13} {len(base_by_src[s_]):>3} 種")
    lines += ["", "## jerk 中央値（カテゴリ候補 → 選抜後。単位は collect_dpo と同じ 3階差RMS/dt³）", ""]
    for cat in cats:
        b = jerk_before[cat]; af = np.array([r["jerk"] for r, _ in picked[cat]], float)
        if len(b):
            lines.append(f"- {cat:<24} {np.nanmedian(b):>8.1f} → {np.nanmedian(af) if len(af) else float('nan'):>8.1f}"
                         f"  (n {len(b)} → {len(af)})")
    lines += ["", "## 除外した本数（ソース × 理由。全カテゴリ・全ソースの走査分）", ""]
    for (s_, why), n in sorted(excl.items()):
        lines.append(f"- {s_:<13} {why:<28} {n:>6}")
    lines += ["", "libero_10 の扱い: カテゴリ本数を優先し一律間引きはしない。上限超過カテゴリの"
              f"抽出順でだけ π 産 libero_10 の重みを {a.damp_l10} に下げる（RECIPE の踏襲）。", ""]
    table = "\n".join(lines)
    print(table, flush=True)
    if tot_u == 0:
        return 1
    if a.dry:
        print("(dry: 何も書かない)", flush=True)
        return 0

    # ---- 書き出し ----
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = {"stride10": 10, "stride8": 8, "human": 10}
    select = {g: defaultdict(dict) for g in groups}
    meta = {}
    n_link = 0
    for cat in cats:
        for r, m in picked[cat]:
            g = SOURCE_GROUP[r["src"]][0]
            gd = out / g
            gd.mkdir(exist_ok=True)
            name = f"{r['src']}__{r['file'].name}"
            dst = gd / name
            if not dst.exists():
                dst.symlink_to(r["file"].resolve())
                n_link += 1
            select[g][name][str(r["idx"])] = m
            meta[r["task"]] = {"suite": r["suite"], "category": cat}
    for g in groups:
        if select[g]:
            (out / g / "SELECT.json").write_text(json.dumps(select[g], indent=0, sort_keys=True))
    (out / "GROUPS.json").write_text(json.dumps({g: st for g, st in groups.items() if select[g]}))
    (out / "MIX.md").write_text(table + "\n")
    Path(a.meta_out).write_text(json.dumps(meta))
    print(f"mix[bal]: リンク {n_link} ファイル / タスク {len(meta)} / エピソード {tot_u}（重み付き {tot_w}）"
          f" → {out}  (GROUPS.json, <group>/SELECT.json, MIX.md)", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", required=True, choices=["t1", "t2", "f5", "bal"])
    ap.add_argument("--dpo", help="t1/t2/f5 で必須")
    ap.add_argument("--pi05", help="t1/t2/f5 で必須")
    ap.add_argument("--tc", required=True, help="task_classification.json")
    ap.add_argument("--out", required=True, help="mix ディレクトリ(symlink)")
    ap.add_argument("--meta-out", required=True, help="task_meta.json の出力先")
    # --- bal 専用 ---
    ap.add_argument("--cap", type=int, default=1500, help="bal: カテゴリごとの本数")
    ap.add_argument("--cats", default="",
                    help='bal: 採るカテゴリのカンマ区切り部分集合(既定=7 カテゴリ全部)。'
                         '例 "Light Conditions,Background Textures,Language Instructions"(T1 の 3 カテゴリ)')
    ap.add_argument("--cap-min-excl", default="", help="指定するとカテゴリ上限を「最少カテゴリの本数(基タスク上限適用後)」に揃える(均等配合、複製なし)。値は最少の計算から除くカテゴリ(| 区切り、例: Language Instructions)")
    ap.add_argument("--sources", default="pool_pi05,pool_oft,pool_t2boost,pool_lp",
                    help="bal: プールのパス(カンマ区切り)。basename でソース種別を判定する")
    ap.add_argument("--lang-pool", default="", help="bal: work/make_lang_pool.py の出力(pool_lp_lang)")
    ap.add_argument("--task-cap", type=int, default=0,
                    help="bal: 基タスク(bddl の元タスク)ごとの上限本数。0=自動 max(2*ceil(cap/基タスク数),10)")
    ap.add_argument("--jerk-drop", type=float, default=0.25,
                    help="bal: 基タスク単位で層化し jerk の大きい上位この割合を落とす（0=無効）")
    ap.add_argument("--jerk-cache", default=str(Path(__file__).resolve().parent.parent / "work/lp_jerk_cache.json"),
                    help="bal: meta に jerk が無いソース(lp)の計算結果キャッシュ")
    ap.add_argument("--max-dup", type=int, default=0,
                    help="bal: 上限未達カテゴリの複製倍率の上限（0=無制限。cap まで複製）")
    ap.add_argument("--damp-l10", type=float, default=0.5,
                    help="bal: π産(pool_pi05/pool_t2boost)の libero_10 を上限超過時の抽出で"
                         "この重みに下げる（RECIPE の 0.5 倍間引きの踏襲。未達カテゴリでは掛けない）")
    ap.add_argument("--dry", action="store_true", help="bal: リンクを張らず配合表だけ出す")
    ap.add_argument("--mode-major", nargs="?", const=MODE_CATS_DEFAULT, default="",
                    help="★09/30 r2mode: 基タスクごとに接近の向きの多数派だけ残す(値は対象カテゴリ、| 区切り。省略時は照明/背景/カメラ/ノイズ/言い換え)")
    ap.add_argument("--cat-share", default="",
                    help="bal: カテゴリの比率で上限を決める(10/01 r2r1mix = R1 の配合比)。例 ris=0.487,light=0.361,cam=0.047,ol=0.032,lang=0.027,bg=0.025,noise=0.022。"
                         "どれかのカテゴリが尽きる最大の総数に揃える(複製なし)。指定すると --cap-min-excl と --cap は使わない")
    ap.add_argument("--ris-mult", type=float, default=1.0,
                    help="bal: Robot Initial States の上限だけ cap × この倍率(10/01 r2ris。均等配合の cap を決めた後に掛ける)")
    ap.add_argument("--l90-share", type=float, default=None,
                    help="★09/30 LIBERO-90 の取り分(カテゴリごと、抽出順の重みで調整)。0 で LIBERO-90 を外す。未指定は従来どおり")
    ap.add_argument("--total", type=int, default=0,
                    help="★ 10/04 r2t1c / r2t2c(ユーザーの指示): --cat-share の総数の上限(0 = 手持ちが許す最大)")
    ap.add_argument("--exclude-eps", default="",
                    help="★ 10/04 除外するエピソードの json([[ソース, ファイル名, エピソード番号], ...])。RIS の後退する本など(oft_gpu/ris_retreat_list.py)")
    ap.add_argument("--detour-drop", type=float, default=0.0,
                    help="★ 10/02 r2uni: カテゴリ×基タスクごとに接近のまっすぐさの低い下位この割合を落とす(出どころは見ない。0 = しない)")
    ap.add_argument("--max-disp", type=float, default=0.0,
                    help="採用条件を厳しくする: 非対象物の最大変位がこの値(m)以下の本だけ(0=無効)。例 0.0002 = 0.2mm(R2 実験 3「余裕のある成功」)")
    ap.add_argument("--extra", default="",
                    help='t1/t2/f5: 追加プール(カンマ区切り)。"path" か "path:Cat1;Cat2"(そのカテゴリだけ)。'
                         '例 "pools/pool_rp_pi_objects,pools/pool_t2boost:Sensor Noise,pools/pool_kick_camera"(f5x レグ 2026-09-07)')
    ap.add_argument("--ruler-init-min", type=int, default=-1,
                    help="★ 10/29 物差しの課題も学習に入れ、init_off がこの値以上で集めたファイルだけ採る(物差しは init 0〜3)。-1 = 従来どおり課題ごと除く")
    a = ap.parse_args()
    global MAX_DISP, RULER_INIT_MIN
    MAX_DISP = float(a.max_disp)
    RULER_INIT_MIN = int(a.ruler_init_min)
    if a.leg == "bal":
        return mix_bal(a)
    if not (a.dpo and a.pi05):
        ap.error("--dpo と --pi05 は t1/t2/f5 で必須")

    tc = json.load(open(a.tc))
    suite_of = {t["name"]: sk for sk, ts in tc.items() for t in ts}

    picks = scan(Path(a.dpo))
    # t1: Light/Background 側だけを pool_pi05 から足す(T2のカテゴリ強調をT1categoryへ適用)
    want = {"t2": ("Robot Initial States",),
            "t1": ("Light Conditions", "Background Textures")}.get(a.leg)
    picks += scan(Path(a.pi05), want_cat=want)
    for spec in [x for x in a.extra.split(",") if x.strip()]:
        path, _, cats = spec.partition(":")
        wc = tuple(c.strip() for c in cats.split(";") if c.strip()) or None
        n0 = len(picks); picks += scan(Path(path.strip()), want_cat=wc)
        print(f"  extra {path.strip()}{' ' + str(wc) if wc else ''}: +{len(picks) - n0} ファイル")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {}
    c = Counter()
    for f, tid, cat in picks:
        dst = out / f"{f.parent.name}__{f.name}"
        if not dst.exists():
            dst.symlink_to(f.resolve())
        su = suite_of.get(tid) or suite_of.get(STRIP.sub("", tid)) or "libero_10"
        meta[tid] = {"suite": su, "category": cat}
        c[cat] += 1
    Path(a.meta_out).write_text(json.dumps(meta))
    print(f"mix[{a.leg}]: {len(picks)} ファイル → {out}")
    for k, v in c.most_common():
        print(f"    {k:<26}{v:>5} ファイル")
    if not picks:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
