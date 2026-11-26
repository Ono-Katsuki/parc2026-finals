#!/usr/bin/env python3
"""★ 11/06 超ミニモデル(PAI の軽い手の T3 版)に DAgger を足す段階 1。ユーザーの指示。
   入力: 固定 DINOv2-small(正面・手首)+ 状態 8 + 最初の物の位置と置き場所の手先からの差。文は使わない(目標の位置が課題を決める)。切り替えの規則は持たない = 段取りも頭が学ぶ。
   先生: tool_hand.py の f15(本当の位置、高さ 15cm)と同じ段取り。データ生成専用。提出物に入らない。本当の位置は段階 1 の上限の測定で、提出に使えない。
   teach: 先生だけ or 生徒が動かしたあとに先生へ交代。先生の区間の「次の 8 手」だけをラベルにし、成功・衝突なしの試行だけ残す。
   train: 全 shard で頭を学習。eval: 公式と同じ成功判定で生徒か先生(--teacher、物差しの確認)を測る。
   usage: mini_dagger.py teach --tasks work/t3lite/gtr_bddl --out D --eps 4 [--head H --takeover 0.8] [--shard 0/3]
          mini_dagger.py train --data D1,D2 --head H [--hidden 512 --epochs 30]
          mini_dagger.py eval --head H | --teacher  [--list work/evalcfg/t3_u40.txt] --out R.json [--shard 0/3]"""
import argparse, json, math, os, random, re, sys, time
from pathlib import Path
import numpy as np, torch
R = Path(__file__).resolve().parents[2]; FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
for _p in (R, R / "work", FIN, R / "oft_gpu"): sys.path.insert(0, str(_p))
CHUNK = 1; CAM = 128; MAXS = 300; HOVER = float(os.environ.get("HOVER", 0.15)); GRASP_DZ = float(os.environ.get("FXGDZ", 0.02)); FXPRE = float(os.environ.get("FXPRE", 0)); FXSTALLN = int(os.environ.get("FXSTALLN", 0)); PLACE_DZ = 0.06; TRIES = 3; GAIN = float(os.environ.get("GAIN", 8.0))
ROBOT_ACT = None; RIM_D = float(os.environ.get("RIM_DEPTH", 0.015)); RIMV_AX = int(os.environ.get("RIMV_AX", 0))

TFIX = int(os.environ.get("TFIX", 0)); PLACE_NEAR = float(os.environ.get("PLACE_NEAR", 0.02)); PLACE_HYS = int(os.environ.get("PLACE_HYS", 0)); RETRY = int(os.environ.get("RETRY", 0))
UNSTICK = int(os.environ.get("UNSTICK", "0")); STALLOPEN = int(os.environ.get("STALLOPEN", "0")); INHAND = int(os.environ.get("INHAND", "0")); MISSW = float(os.environ.get("MISSW", "0.0035")); WIDE = int(os.environ.get("WIDE", "0"))   # ★ 11/10 幅の広い物を掴めたと読む
HW_LO = .004 if MISSW >= .0035 else MISSW
MOVEOPEN = int(os.environ.get("MOVEOPEN", 0)); CLOSE_EPS = float(os.environ.get("CLOSE_EPS", 0.0003)); HOVERDOWN = int(os.environ.get("HOVERDOWN", 0)); SQG = float(os.environ.get("SQG", 0)); SQD = float(os.environ.get("SQD", 0.125))   # ★ 11/11 先生 v3(速さ。既定は従来と同じ): 開きながら寄る / 指が止まり切ってから上げる / 寄る間にホバーの高さへ降りる / 目標の手前の減速を平方根に
CARRYH = float(os.environ.get("CARRYH", 0)); OPENDESC = int(os.environ.get("OPENDESC", 0))   # ★ 11/11 昼 先生 v4: 開き直す間も掴む点へ降り続ける(その場で開くと「止まっている = 物に当たった」と読んで空中で開閉を 300 step まで繰り返した。モカ 6 本)
PLACE_SERVO = int(os.environ.get("PLACE_SERVO", 0)); ZTOP_TGT = float(os.environ.get("ZTOP_TGT", 0))   # ★ 11/11 先生 v2: 降ろす間も水平を合わせ続ける / 置き場が元の場所より高いとき運ぶ高さを置き場から決める
CLDESC = float(os.environ.get("CLDESC", 0)); CLDESC_XY = float(os.environ.get("CLDESC_XY", 0.008))   # ★ 11/21 先生 v6 の候補(既定 0 = 従来と同じ): 掴む高さの CLDESC m 上から、降りながら閉じ始める。手先の軌道は従来と同じ(同じ的へ同じ比例で降り、同じ高さで止まる)で、閉じる命令だけ早い。π は閉じる命令までのしっぽ 2 step・完全な止まり 0、T3 は 10・7〜10(r3x 11/21 01:55)。縁つまみ・やり直し中・つかえて止まったときは従来どおり
OVG = float(os.environ.get("OVG", 0)); UPB = float(os.environ.get("UPB", 0)); NTOP = float(os.environ.get("NTOP", 0)); OVP = float(os.environ.get("OVP", 0))   # ★ 11/21 先生 v7 の候補(既定 0 = 従来と同じ)。比例の減速のしっぽ(残りの 1 割ずつ)を切る: OVG = 掴む降下の的を OVG m 下に置く(止まる高さ・閉じる条件は同じ)/ UPB = 運ぶ高さの UPB m 手前から水平を始める(上がり続けながら。従来 0.03)/ NTOP = 置き場の真上と読む水平の幅(上での値。従来 0.02。PLACE_SERVO と組で)/ OVP = 置く降下の的を OVP m 下に(開く高さは同じ)
def held_by_fingers(w, dw, opn, ww=.0388):   # ★ 11/10 指だけの持ち判定(mini3 の規則・mini4.see・relabel で共通)。既定(WIDE=0・MISSW=.0035)は従来と同じ
    if not opn or dw is None: return False
    if w < .03: return abs(dw) < 2e-4 and w > HW_LO
    return bool(WIDE) and w < ww and -1.5e-4 < dw <= 2e-5   # 幅の広い物。開き切る手前(0.0385〜0.0392)は開く途中でも遅い → 向き(dw ≤ 0)で分ける
# ★ 11/11 昼 手先を回して掴む型(物の名前だけで決まる定数。tyaw の実測: フライパンの柄 10/12・本の上の縁 9/20、回さないと 0/12・1/20)
WIDEW = float(os.environ.get("WIDEW", .0388)); YKR = float(os.environ.get("YKR", 20)); YMAX = float(os.environ.get("YMAX", 80))
wr = lambda a, m=360: (a + m / 2) % m - m / 2
def gyaw_of(name):   # → (物の座標での掴む点[m], 手先の yaw = 物の yaw + この度数 を ±90 に畳む)
    n = (name or "").lower()
    if "frypan" in n or "frying" in n: return (np.array([0.15, 0.0, 0.01]), 0.0)
    if os.environ.get("MOKAYC") and "moka" in n: return (np.zeros(3), float(os.environ["MOKAYC"]))   # ★ 11/13 測定: モカは物の yaw が 0/180 ± 15 度のとき指が取っ手に載って掴めない(4/4 失敗、それ以外 6/6 成功)→ 手首を 物の yaw + この度数 へ。既定オフ
    for kv in filter(None, os.environ.get("TYC", "").split(",")):   # ★ 11/13 測定用: 型(名前の部分文字列):度数 を並べる(例 butter:90,pudding:90)。既定は空 = 従来どおり
        if kv.split(":")[0] in n: return (np.zeros(3), float(kv.split(":")[1]))
    if "book" in n: return (np.array([0.0, 0.0, float(os.environ.get("BOOKZ", 0.10))]), float(os.environ.get("BOOKYC", 110.0)))   # ★ 11/12 仕切り箱の本は 物の yaw + 90(薄い軸を指で挟む)で 0 → 12/26。既定は従来どおり
    return None
def yaw_plan(name, oyaw):   # 物の yaw[度](開始時) → (掴む点の物の中心からのずれ[世界 3], 手先の目標 yaw[度])。型でなければ None
    g = gyaw_of(name)
    if g is None: return None
    c_, s_ = math.cos(math.radians(oyaw)), math.sin(math.radians(oyaw)); o = g[0]
    return np.array([c_ * o[0] - s_ * o[1], s_ * o[0] + c_ * o[1], o[2]]), float(np.clip(wr(oyaw + g[1], 180), -YMAX, YMAX))
def yaw_of(q):   # 物・手先の四元数(xyzw) → z まわりの角度[度]
    from scipy.spatial.transform import Rotation as Rt
    return float(Rt.from_quat(q).as_euler("xyz", degrees=True)[2])
def hand_yaw(q, q0):   # 手先の yaw[度、開始時の向き q0 から]
    from scipy.spatial.transform import Rotation as Rt
    return float((Rt.from_quat(q) * Rt.from_quat(q0).inv()).as_euler("xyz", degrees=True)[2])
class Teacher:   # ★ 11/06 状態だけで決まる先生(段階と手数を持たない)。段階を持つ版は生徒に見えない隠れ状態があり、答えが平均に潰れて動かなかった
    gate = float(os.environ.get("GATE", 0.03))   # 真上へ寄せながら降り始める水平距離(★ 11/21 GATE: 測定用。既定は従来と同じ)
    inhand = None  # ★ 11/11 INHAND を個体ごとに(None = 環境変数)。DAgger で「本当の位置で動かす先生」だけ ON にする
    rim = None    # ★ 11/07 縁つまみ(椀・皿): (物の位置から縁の壁の中心への水平の差 2, 物の位置から縁の上端までの高さ)。None なら中心を掴む
    def __init__(s): s.wp = None; s.z0 = None; s.zp = None; s.miss = 0; s.wclosed = False; s.stuck = 0; s.up = 0
    def enter(s, *a): pass
    th = None     # ★ 11/11 昼 手先の目標 yaw[度、開始時の向きから]。None なら回さない(従来どおり)
    def act(s, e, op, tgt, w, o0, y=None):   # y = いまの手先の yaw[度、開始時から]。op・o0 は「掴む点」(回して掴む型は yaw_plan のずれを足した点)
        a = s._act(e, op, tgt, w, o0)
        if s.th is not None and y is not None:
            err = wr(s.th - y); a[5] = float(np.clip(err / YKR, -0.3, 0.3))
            if abs(err) > 15 and w > 0.036 and a[6] < 0 and a[2] < 0 and e[2] < float(o0[2]) + HOVER + 0.02: a[2] = 0.0   # 回し切るまで降りない
        return a
    def _act(s, e, op, tgt, w, o0):
        z0 = float(o0[2]); dw = 0.0 if s.wp is None else w - s.wp; s.wp = w; dz = 1.0 if s.zp is None else e[2] - s.zp; s.zp = e[2]; ztop = z0 + HOVER + 0.05
        if ZTOP_TGT and tgt is not None: ztop = max(ztop, float(tgt[2]) + ZTOP_TGT)   # ★ 11/11 電子レンジの上(1.12)へ元の高さ + 20cm(1.10)で運ぶと側面に当たって 300 step
        def go(t, g):
            x = np.asarray(t, float) - e; d = x * GAIN
            if SQG: d = np.sign(x) * np.maximum(np.abs(d), np.minimum(np.sqrt(np.abs(x) / SQD), np.abs(x) * SQG))   # ★ 11/11 比例だけだと残り 9cm の降下に 24 step(1 step で残りの 1 割)。遠くは平方根・近くは SQG 倍の比例
            return np.concatenate([np.clip(d, -1, 1), np.zeros(3), [g]]).astype(np.float32)
        if w > .02: s.wclosed = False   # 指が開いたら次の閉じを数え直す
        lifted = op[2] - z0 > 0.02
        if (INHAND if s.inhand is None else s.inhand) and not lifted and tgt is not None and np.linalg.norm(o0[:2] - op[:2]) > 0.04 and MISSW < w < 0.0392 and dw <= 2e-4 and np.linalg.norm((e - op)[:2]) < 0.06 and 0 < e[2] - op[2] < 0.15:
            lifted = True   # ★ 11/10 INHAND: 置き場が元の場所より低い(引き出し・コンロ・皿の上 → 卓上)と、降ろす途中で「元の高さ + 2cm 未満」を通り「置けた」と読んで 20cm 上で開閉を繰り返した。元の場所から離れて指に挟まっている間は持っている
        if tgt is not None and np.linalg.norm((op - tgt)[:2]) < 0.04 and not lifted and np.linalg.norm(o0[:2] - op[:2]) > 0.04:
            return go(np.array([e[0], e[1], ztop]), -1)   # 置けたあと
        if lifted and tgt is not None:
            if CARRYH: ztop = max(ztop, z0 + CARRYH + getattr(s, 'cadd', 0.0) + float(e[2] - op[2]))   # ★ 11/11 昼 CARRYH: 運ぶ高さを「手先」でなく「物」で決める。縁で吊るマグは手先が物の 13cm 上にあり、手先 +20cm では物は 7cm しか上がらず途中のマグを 10cm 押した(LR5 5 本)
            near = np.linalg.norm((e - tgt)[:2] - (e - op)[:2]) < (PLACE_NEAR if (PLACE_HYS and e[2] < ztop - 0.03) else (NTOP or 0.02) if PLACE_HYS else PLACE_NEAR)   # ★ 11/09 PLACE_HYS: 降り始めたら PLACE_NEAR まで降り続ける(上では 2cm で降り始める)   # 物が置き場所の真上(★ 11/09 2cm だと境目で上げ下げを 300 step 続けた。置き場の領域は 14〜23cm)
            if not near:
                return go(np.array([e[0], e[1], ztop]), 1) if e[2] < ztop - (UPB or 0.03) else go(np.array([tgt[0] + e[0] - op[0], tgt[1] + e[1] - op[1], ztop]), 1)
            zp = tgt[2] + PLACE_DZ + (e[2] - op[2])
            if FXSTALLN:   # ★ 11/14 FXSTALLN: 運ぶ高さのまま降りられない(手が開いた引き出しに乗り上げた KS5: 10cm 上で 300 step)→ FXSTALLN step 続けて止まっていたら開く。測定用、既定 0 = 従来どおり
                s.stn = getattr(s, "stn", 0) + 1 if (e[2] > zp + 0.015 and abs(dz) < 3e-4) else 0
                if s.stn >= FXSTALLN: return go(e, -1)
            if STALLOPEN and e[2] > zp + 0.015 and e[2] < ztop - 0.04 and abs(dz) < 3e-4: return go(e, -1)   # ★ 11/10 STALLOPEN: 降ろす途中で止まった = 物が下に着いた(吊り下がったケチャップは予定より 13cm 高く着き、押し続けて 180 step)→ 開く
            if e[2] > zp + 0.015: return go(np.array([tgt[0] + e[0] - op[0], tgt[1] + e[1] - op[1], zp - OVP]) if PLACE_SERVO else np.array([e[0], e[1], zp - OVP]), 1)   # ★ 11/11 PLACE_SERVO: 降ろす間に物が指の中で揺れて 3〜4cm ずれ、境目で上げ下げ(KS5)・トレイの縁に置く(LR4)
            return go(e, -1)   # 開く
        ge = op + [0, 0, GRASP_DZ] if s.rim is None else op + [s.rim[0][0], s.rim[0][1], s.rim[1] - RIM_D]
        ge0z = float(ge[2])
        if s.rim is not None and getattr(s, "rimvis", None):   # ★ 11/09 RIM_VIS: 縁は「物の中心から手先の向き × 種類ごとの半径」・高さは種類ごとの定数(本当の形を使わない = 頭の入力から決まる)
            R_, H_ = s.rimvis; u_ = (e - op)[:2]; n_ = np.linalg.norm(u_); u_ = u_ / n_ if n_ > 1e-6 else np.array([1.0, 0.0])
            if RIMV_AX: u_ = np.array([0.0, float(s.rimsg) if getattr(s, "rimsg", None) else 1.0 if (e - op)[1] >= 0 else -1.0])   # rimsg: 11/14 測定専用(壁の側を外から指定)
              # ★ 11/10 夜 RIMV_AX: 指が閉じる向き(実測で常に y)に沿った壁のうち手先に近い側。手先の向きの壁だと指が壁と平行に閉じて挟めない
            ge = op + [u_[0] * R_, u_[1] * R_, H_ - RIM_D]   # 縁は上端の 1.5cm 下で挟む(bowl_teacher と同じ深さ)
        xy = np.linalg.norm((ge - e)[:2]); near = xy < 0.03 and e[2] - ge[2] < 0.10   # マグのように背の高い物は縁で止まる → 中心より高くても掴みに行く
        if RETRY and s.up > 0:   # ★ 11/10 つかえたら 5cm 上げてから狙い直す
            s.up -= 1; return go(np.array([e[0], e[1], max(e[2], ge0z + 0.08)]), -1)
        if RETRY and s.miss:   # ★ 11/10 RETRY: 掴み損ねて開き直すたびに狙いを 1cm ずらす(同じ推定で同じ外れ方を繰り返していた)
            ge = ge + np.array([(0, 0, 0), (.01, 0, -.005), (-.01, 0, -.005), (0, .01, -.005), (0, -.01, -.005)][s.miss % 5])
        cz = 0.012 if s.rim is None else 0.004
        cd = bool(CLDESC) and s.rim is None and not lifted and not (RETRY and s.miss) and xy < CLDESC_XY and ge[2] + cz < e[2] <= ge[2] + cz + CLDESC and abs(dz) >= 0.0005   # ★ 11/21 CLDESC: 降りながら閉じてよい区間(真上・降りている途中・掴む高さのすぐ上)
        if FXPRE and s.rim is None and not lifted and xy <= s.gate and not (RETRY and s.miss):   # ★ 11/14 FXPRE: 降りる間は指を物の幅 + 余裕まで狭めておく(全開の指はトレイ・籠の壁に載る/押す)。測定用、既定 0 = 従来どおり
            if e[2] > ge[2] + cz and not (near and abs(dz) < 0.0005):
                s.pre = 1; return go(ge, 1 if w > FXPRE + .003 else -1 if w < FXPRE - .003 else 0)
            if getattr(s, "pre", 0): s.pre = 0; return go(e, 1)
        if w < 0.036:   # 指が閉じ気味
            mo = MOVEOPEN and xy > s.gate   # ★ 11/11 MOVEOPEN: 掴む点の真上にいないなら、開くのを待たずに開きながら寄る(ホームの指は半開きで、毎回 8 step 止まって待っていた)
            if dw > 0.0002 and (TFIX and near and e[2] <= ge[2] + cz + 0.01): return go(e, 1)
            if dw > 0.0002 and not mo: return go(ge if OPENDESC and not lifted else e, -1)   # 開いている途中(★ 11/08 TFIX: 掴む位置にいるなら開いている途中でも閉じる。生徒のためらいを追認しない)
            if dw <= 0.0002 and (not near or w < MISSW):                                  # 持てていない → 開いてやり直す(★ 11/10 MISSW: 空で閉じると 0.0005〜0.0015。0.0035 だとマグの壁(0.003〜0.005)を「空振り」と読んで開閉を 220 step 繰り返した)
                if w < MISSW and not s.wclosed: s.miss += 1
                s.wclosed = w < MISSW
                if not mo: return go(ge if OPENDESC and not lifted else e, -1)
            elif dw <= 0.0002 and dw < -CLOSE_EPS: return go(ge if cd else e, 1)             # 閉じている途中(★ 11/21 CLDESC の区間は降下を続ける)
            elif dw <= 0.0002: return go(np.array([e[0], e[1], ztop]), 1)                  # 指が止まった → 上げる
        if WIDE and near and 0.036 <= w < (WIDEW if s.rim is None else .0388) and -1.5e-4 < dw <= 2e-5 and abs(dz) < 0.002 and e[2] - ge[2] < 0.05:
            return go(np.array([e[0], e[1], ztop]), 1)   # ★ 11/10 WIDE: 幅の広い物(モカの胴 7.6cm)は指が 3.8cm で止まる = 掴めている。0.036 未満だけを「掴めた」と読んで 220 step 閉じ続けていた
        if near and dw < -0.0003 and (TFIX < 2 or e[2] <= ge[2] + cz + 0.015): return go(ge if cd else e, 1)   # 閉じ始めたら続ける(境界で開閉を繰り返さない)。★ 11/08 TFIX=2: 掴む高さの近くだけ(6〜9cm 上で指の揺れを「閉じ始め」と読み 15/29 の空振り)
        if xy > s.gate:
            hz = z0 + HOVER
            if UNSTICK and e[2] < hz - 0.03 and abs(dz) < 5e-4: return go(np.array([ge[0], ge[1], hz]), -1)   # ★ 11/10 UNSTICK: 腕を畳んだ姿勢からは真上へ上がり切れない(モカ ep1 は 8cm で止まり 300 step) → 止まったら寄せながら上げる
            return go(np.array([e[0], e[1], hz]), -1) if e[2] < hz - 0.03 else go(np.array([ge[0], ge[1], hz if HOVERDOWN else max(e[2], hz)]), -1)
        if cd: return go(ge, 1)   # ★ 11/21 CLDESC: 閉じ始める(降下は続ける。掴む高さに着いたら下の行で従来どおりその場で閉じる)
        # ★ 11/07 縁は 1.1cm 手前で閉じると壁に 4mm しか掛からず指が空を切った → 縁は 4mm まで降りる
        if e[2] <= ge[2] + cz or (near and abs(dz) < 0.0005 and (s.rim is None or e[2] - ge[2] < 0.008)):
            if RETRY and w > 0.036 and abs(dw) < 1e-4 and e[2] > ge[2] + cz + 0.01:   # ★ 11/10 閉じる命令でも指が動かず予定の高さより上で止まっている = 指が物の上に乗っている
                s.stuck += 1
                if s.stuck > 12: s.stuck = 0; s.miss += 1; s.up = 15
            else: s.stuck = 0
            return go(e, 1)   # ★ 11/07 縁つまみは指の開閉待ちの静止を「当たった」と読んで開閉を繰り返した → 掴む高さの近くだけ   # 掴む高さ、または物に当たって止まった → 閉じる
        return go(ge - np.array([0.0, 0.0, OVG]), -1)   # 真上へ寄せながら降りる(★ 11/21 OVG: 的だけ下へ。止まる高さは上の行のまま)

# 以下 2 つは work/bowl_teacher.py から写した(あちらは読み込むと引数を解析する)
def geom_verts(env, bw):   # ★ 11/14 物の当たり形状の頂点(世界座標)
    m = env.sim.model
    names = [m.body_id2name(j) for j in range(m.nbody)]
    bid = m.body_name2id(bw + "_main") if (bw + "_main") in names else m.body_name2id(bw)
    root = m.body_rootid[bid]; V = []
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] != root or (m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 0):
            continue
        Rg = env.sim.data.geom_xmat[g].reshape(3, 3); pg = env.sim.data.geom_xpos[g]
        if m.geom_type[g] == 7:
            mid = m.geom_dataid[g]; a0, n0 = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            V.append(m.mesh_vert[a0:a0 + n0] @ Rg.T + pg)
        elif m.geom_type[g] == 6:
            cs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
            V.append(cs @ Rg.T + pg)
    return np.concatenate(V)


def rim_geometry(env, bw):
    V = geom_verts(env, bw)
    c = V[:, :2].mean(0); ztop = float(V[:, 2].max()); zbot = float(V[:, 2].min())
    r = np.linalg.norm(V[V[:, 2] > ztop - 0.01][:, :2] - c, axis=1)
    return c, ztop, zbot, float(np.percentile(r, 5)), float(r.max())


def finger_axis(env):
    m = env.sim.model; names = [m.body_id2name(j) for j in range(m.nbody)]
    lf = next(n for n in names if n and "leftfinger" in n); rf = next(n for n in names if n and "rightfinger" in n)
    d = env.sim.data.body_xpos[m.body_name2id(rf)] - env.sim.data.body_xpos[m.body_name2id(lf)]
    return d / np.linalg.norm(d)


def clearance(sc, p2, z0):   # ★ 11/08 点 p2 の真上の空き[m](手の幅ぶん 5 本の光線の最小、物自身は除く)。当たらなければ 1
    import mujoco
    m = sc.env.sim.model._model; d = sc.env.sim.data._data; bid = sc.env.sim.model.body_name2id(sc.obj + "_main") if (sc.obj + "_main") in [sc.env.sim.model.body_id2name(j) for j in range(sc.env.sim.model.nbody)] else sc.env.sim.model.body_name2id(sc.obj)
    root = int(sc.env.sim.model.body_rootid[bid]); gid = np.zeros(1, np.int32); best = 1.0
    for dx, dy in ((0, 0), (.03, 0), (-.03, 0), (0, .03), (0, -.03)):
        dist = mujoco.mj_ray(m, d, np.array([p2[0] + dx, p2[1] + dy, z0 + 0.005]), np.array([0, 0, 1.0]), None, 1, root, gid)
        if dist >= 0: best = min(best, float(dist))
    return best

# ★ 11/10 夜 縁の半径・高さを物の名前だけから決める定数(rimgeo_u40 の実測: 壁の中ほどの半径 / 上端の高さ)。頭の経路と本当の位置の先生で共通
def rvis_of(name):
    n = (name or "").lower().replace("_", " ")
    if "bowl" in n: return (0.040, 0.035) if "white" in n else (0.053, 0.052)
    if "plate" in n: return (0.053, 0.052)
    if "mug" in n: return (0.044, 0.139) if "red" in n else (0.049, 0.103) if "yellow" in n else (0.047, 0.110)
    return None
def rim_of(sc):   # ★ 11/07 本当の形から縁の点(上限の測定用)。指が閉じる向きに沿って、手先に近い側の壁
    c, ztop, zbot, r_in, r_out = rim_geometry(sc.env, sc.obj); u = finger_axis(sc.env)[:2]; u = u / np.linalg.norm(u)
    oth = [np.asarray(sc.o[k])[:2] for k in sc.o if k.endswith("_pos") and not k.startswith("robot0") and "_to_" not in k and k[:-4] != sc.obj and abs(np.asarray(sc.o[k])[2] - sc.op()[2]) < 0.15]
    def room(v): q = c + v * (r_out + 0.03); return min([np.linalg.norm(q - p_) for p_ in oth] or [9.0])   # 外側の指の先と他の物の距離
    if os.environ.get("RIM_SIDE") == "clear":   # ★ 11/08 真上が空いている壁(引き出しの中の椀で手前の壁が天板の下 → 手が天板に当たって 19cm 上で止まった)。両方空いていれば手先に近い壁
        cl = {sg: clearance(sc, c + sg * u * (r_in + r_out) / 2, ztop) for sg in (1, -1)}; near_sg = 1 if np.linalg.norm(c + u - sc.eef()[:2]) < np.linalg.norm(c - u - sc.eef()[:2]) else -1
        sg = near_sg if min(cl.values()) > 0.2 else max(cl, key=cl.get)
        return (c + sg * u * (r_in + r_out) / 2 - sc.op()[:2], ztop - sc.op()[2])
    if os.environ.get("RIM_SIDE") == "eef":   # ★ 11/07 頭から見える情報だけで決まる側(手先に近い壁)。隣の物は頭の入力に無い
        return (c + (u if np.linalg.norm(c + u - sc.eef()[:2]) < np.linalg.norm(c - u - sc.eef()[:2]) else -u) * (r_in + r_out) / 2 - sc.op()[:2], ztop - sc.op()[2])
    if room(-u) > room(u) + 0.01 or (abs(room(-u) - room(u)) <= 0.01 and np.linalg.norm(c + u - sc.eef()[:2]) > np.linalg.norm(c - u - sc.eef()[:2])): u = -u   # ★ 11/07 隣の物から遠い側の壁(近い側は外の指が隣に乗って 2cm 浮いた)
    pw = c + u * (r_in + r_out) / 2; return (pw - sc.op()[:2], ztop - sc.op()[2])

_TX = None
def TX():
    global _TX
    if _TX is None:
        sys.path.insert(0, str(R / "work/teacher")); av = sys.argv; sys.argv = [av[0]]
        import teacher_x; sys.argv = av; _TX = teacher_x
    return _TX

def home_robot(env):   # ★ 11/11 公式の init はロボットがホーム(q = init_qpos・指は開)。順方向の終わりの状態は手が物の上か掴んだまま → ベンチ外の評価も手本も「物に手が掛かった所」から始まっていた。HOME_START=0 で従来
    if os.environ.get("HOME_START", "1") == "0": return
    rb = env.robots[0]; d = env.sim.data
    d.qpos[rb._ref_joint_pos_indexes] = rb.init_qpos; d.qvel[rb._ref_joint_vel_indexes] = 0
    d.qpos[rb._ref_gripper_joint_pos_indexes] = [0.0208, -0.0208]; d.qvel[rb._ref_gripper_joint_vel_indexes] = 0
    env.sim.forward(); rb.controller.update(force=True); rb.controller.reset_goal()
ANOISE = float(os.environ.get("ANOISE", 0)); _ARNG = np.random.default_rng(int(os.environ.get("ANOISE_SEED", 0)))
OPENW = float(os.environ.get("OPENW", 0)); DZCLIP = float(os.environ.get("DZCLIP", 0)); ONOISE = float(os.environ.get("ONOISE", 0)); _ORNG = np.random.default_rng(int(os.environ.get("ANOISE_SEED", 0)) + 1)
def _onoise(o):   # ★ 11/12 測定専用: 公式 rollout の apply_observation_noise と同じ(状態は N(0, σ)、画像は N(0, 255σ))。方策が読む欄だけに掛ける
    o = dict(o)
    K = os.environ.get("ONOISE_KEYS", "pos,quat,grip,image").split(",")   # 切り分け用: どの欄に掛けるか
    for k, n in (("robot0_eef_pos", "pos"), ("robot0_eef_quat", "quat"), ("robot0_gripper_qpos", "grip")):
        if n in K: v = np.asarray(o[k]); o[k] = (v + _ORNG.normal(0, ONOISE, v.shape)).astype(v.dtype)
    for k in ("agentview_image", "robot0_eye_in_hand_image"):
        if "image" in K: v = np.asarray(o[k]); o[k] = np.clip(v + _ORNG.normal(0, ONOISE * 255, v.shape), 0, 255).astype(v.dtype)
    return o
class Scene:
    QA = None; GN = 0.0; RNG = np.random.default_rng(0)   # ★ 位置当ての誤差の見立て(試行ごとに固定の誤差 σ、高さは半分)
    def __init__(s, bp, inits=None):
        from libero.libero.envs import OffScreenRenderEnv
        __import__("sys").path.insert(0, __import__("os").path.expanduser("~/dev/PARC2026_pre/work")); __import__("macfix").install()   # ★ 11/18 Mac の真っ黒な描画の当て布(測定専用)
        s.bp = bp; s.text = bp.read_text(); s.inits = inits
        s.ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", s.text, re.S).group(1).split()) if "obj_of_interest" in s.text else set()
        gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", s.text, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
        s.obj, s.region = gm[0] if gm else ("", "")
        s.env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=CAM, camera_widths=CAM); s.ends = []
        if inits is None and (bp.stem[:1] in "AE" or os.environ.get("ENDS_ALL")):   # ★ 11/09 ENDS_ALL: C・D 型も順方向の終わりの状態から
            src = json.load(open(R / "work/t3_train/BENCH.json")).get(bp.stem.replace("_2g", ""), {}).get("source", "")   # _2g: 11/14 2 物体の目標に書き換えた版(元の課題の順方向の終わりを使う)
            if src: s.ends = TX().end_states(src)
    def reset(s, ep):
        s.env.seed(ep); o = s.env.reset(); dim = s.env.robots[0].action_dim
        if s.inits is not None and len(s.inits): s.env.sim.set_state_from_flattened(np.asarray(s.inits[ep % len(s.inits)])); s.env.sim.forward()
        elif s.ends:   # ★ 11/06 学習用: 公式風の init = 順方向の終わりの状態 + 種のずらし(bddl の乱数配置だと先生が 9%)。静止で動くものは引き直す
            r = random.Random(ep)
            for _ in range(6):
                s.env.reset(); s.env.sim.set_state_from_flattened(s.ends[r.randrange(len(s.ends))]); (None if os.environ.get("NOHOME") else home_robot(s.env)); s.env.sim.forward(); mv = TX().jitter_state(s.env, r, float(os.environ.get("JXY", 0.03)), float(os.environ.get("JYAW", 0.35)))   # JYAW: 11/13 向きのモデルの学習用に yaw の振れ幅を広げる(既定 0.35 = 従来どおり)
                for _ in range(10): o, _, _, _ = s.env.step(np.zeros(dim))
                if max([float(np.abs(s.env.sim.data.qpos[ad:ad + 3] - p_).max()) for ad, p_ in mv] or [0]) <= 0.015: break
        for _ in range(10): o, _, _, _ = s.env.step(np.zeros(dim))
        s.o = o; s.o0 = np.asarray(o.get(f"{s.obj}_pos", np.zeros(3))).copy(); s.gerr = (np.zeros(3), np.zeros(3)) if not Scene.GN else tuple(Scene.RNG.normal(0, Scene.GN, 3) * [1, 1, 0.5] for _ in range(2)); s.done = False; s.t = 0; s.wprev = None; s.zprev = None; s.lift = 0.0; s.eemin = 9.9; s.disp = {}
        try: s.tgt = np.asarray(s.env.sim.data.get_site_xpos(s.region)).copy()
        except Exception: s.tgt = np.asarray(o[f"{s.region}_pos"]).copy() if f"{s.region}_pos" in o else None
        if Scene.QA is not None:   # ★ 11/06 Qwen の答え(最初の正面の画面と指示文だけから)で目標を置き換える。答えが無ければ手先の位置 = 動かない
            q = Scene.QA.get((s.bp.stem, ep)); e = np.asarray(o["robot0_eef_pos"]); s.gerr = (np.asarray(q[0] if q else e) - s.o0, np.asarray(q[1] if q and q[1] is not None else (q[0] if q else e)) - (s.tgt if s.tgt is not None else s.o0))
        if os.environ.get("ORACLE_PLACE"): s.gerr = (s.gerr[0], np.zeros(3))   # ★ 11/10 測定専用: 置き場所の見当だけ本当の位置(置く段の伸びしろの上限)
        s.init = {k[:-4]: np.asarray(o[k]).copy() for k in o if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in s.ooi}
        s.init2 = {k[:-4]: np.asarray(o[k]).copy() for k in o if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] in s.ooi and k[:-4] != s.obj}; s.disp2 = {}; s.mv_t = {}   # ★ 11/12 測定専用: 注目物の欄に載っている支え(取り出し元・置き先)のずれ。採点には使わない(本番の欄の書き方が分からないので、支えも動かさない本を別に数える)
        if ONOISE: s.o = _onoise(s.o)   # 物の位置の欄(台帳用)はそのまま、方策が読む欄だけ
    def step(s, a):
        if s.t == 0: s.tr = [np.asarray(s.o["robot0_eef_pos"], float).copy()]   # ★ 11/10 夜 手先の軌跡(採点と同じ式の jerk・経路長を row に出す。T3 の LB 0.043 = 1 本成功なら係数 0.35 で π の半分)
        if DZCLIP and (not os.environ.get("FXDZHELD") or a[6] > 0): a = np.asarray(a, float).copy(); a[2] = max(a[2], -DZCLIP)   # ★ 11/12 測定: 下向きの速さの上限(全課題共通・観測を見ない後処理)。持ったまま置き先に当てて支えを押すのを弱められるか
        if OPENW and a[6] < 0 and float(s.o["robot0_gripper_qpos"][0]) >= OPENW: a = np.asarray(a, float).copy(); a[6] = 0.0   # ★ 11/16 測定: 指の開きの上限(片指 m)。開く指令でも上限まで開いたら止める(籠・トレイの縁や隣の物を開いた指で押すのを減らせるか)
        if ANOISE: a = np.asarray(a, float) + _ARNG.normal(0, ANOISE, len(a))   # ★ 11/12 測定専用: 公式 rollout の apply_action_noise と同じ(全 7 次元に N(0, σ))。LB の「done なのに 0 点」が摂動で起きるかを見る
        s.wprev = float(s.o["robot0_gripper_qpos"][0]); s.zprev = float(s.o["robot0_eef_pos"][2]); s.o, _, d, _ = s.env.step(np.asarray(a, float)); s.t += 1; s.done = bool(d); op = s.op(); s.tr.append(np.asarray(s.o["robot0_eef_pos"], float).copy())
        s.lift = max(s.lift, float(op[2] - s.o0[2])); s.eemin = min(s.eemin, float(np.linalg.norm(np.asarray(s.o["robot0_eef_pos"]) - op)))
        for n, p0 in s.init.items():
            c = s.o.get(n + "_pos")
            if c is not None: s.disp[n] = max(s.disp.get(n, 0.0), float(np.abs(np.asarray(c) - p0).sum()))
        for n, p0 in getattr(s, "init2", {}).items():
            c = s.o.get(n + "_pos")
            if c is not None: s.disp2[n] = max(s.disp2.get(n, 0.0), float(np.abs(np.asarray(c) - p0).sum()))
        for n, v in list(s.disp.items()) + list(getattr(s, "disp2", {}).items()):   # ★ 11/12 測定専用: 物が初めて 1mm を超えて動いた step・そのときの持ち上げ・指の開き(支えを動かすのが掴む前か・持ち上げか・置くときかを分ける)
            if v > .001 and n not in s.mv_t: s.mv_t[n] = (s.t, round(s.lift, 3), round(float(s.o["robot0_gripper_qpos"][0]), 4), round(float(np.linalg.norm(s.eef()[:2] - s.o0[:2])), 3))
        if ONOISE: s.o = _onoise(s.o)
    def op(s): return np.asarray(s.o.get(f"{s.obj}_pos", s.o0), float)
    def eef(s): return np.asarray(s.o["robot0_eef_pos"], float)
    def collided(s): return any(v > 0.001 for v in s.disp.values())
    def ok(s): return s.done and not s.collided()
    def smooth(s):   # 採点(pipeline/scorer.py)と同じ式: dt 0.05、速度→加速度→jerk のノルムの平均 / 位置の経路長
        P = np.asarray(getattr(s, "tr", []), float)
        if len(P) < 5: return {}
        J = np.linalg.norm(np.diff(P, 3, axis=0) / 0.05 ** 3, axis=1); return dict(jerk=round(float(J.mean()), 3), jrms=round(float(np.sqrt((J ** 2).mean())), 3), path=round(float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()), 3))
    def row(s, ep): return dict(task=s.bp.stem, ep=ep, done=s.done, collided=s.collided(), success=s.ok(), steps=s.t, lift=round(s.lift, 3), ee_min=round(s.eemin, 3), sup_moved={k: round(v, 4) for k, v in getattr(s, "disp2", {}).items()}, mv_t=dict(getattr(s, "mv_t", {})), **s.smooth())

def make_head(d, h):
    n = torch.nn
    return n.Sequential(n.Linear(d, h), n.GELU(), n.Linear(h, h), n.GELU(), n.Linear(h, CHUNK * 7))

def rawstate(o):
    from t3lite import state8
    return state8(np.concatenate([np.asarray(o["robot0_eef_pos"]), np.asarray(o["robot0_eef_quat"]), np.asarray(o["robot0_gripper_qpos"])]))

def goal_vec(sc, e):   # 手先からの差(物の最初の位置・置き場所)。置き場所が無い課題は 0
    o0 = sc.o0 + sc.gerr[0]; t = (sc.tgt if sc.tgt is not None else sc.o0) + sc.gerr[1]; w = float(sc.o["robot0_gripper_qpos"][0]); dw = 0.0 if sc.wprev is None else w - sc.wprev
    return np.concatenate([o0 - e, t - e, o0, t, np.clip((o0 - e) / 0.03, -1, 1), np.clip((t - e) / 0.03, -1, 1), [dw * 100, 0.0 if sc.zprev is None else (e[2] - sc.zprev) * 100]]).astype(np.float32)

class Student:
    def __init__(s, path, enc):
        H = torch.load(path, weights_only=False, map_location="cpu"); s.net = make_head(H["d_in"], H["hidden"]).to(enc.dev); s.net.load_state_dict(H["net"]); s.net.eval(); s.mu = torch.as_tensor(H["mu"]).to(enc.dev); s.sd = torch.as_tensor(H["sd"]).to(enc.dev); s.enc = enc; s.q = []; s.noimg = H.get("noimg", False); s.zero = H.get("zero")
    def act(s, sc):
        if not s.q:
            o = sc.o; f = np.zeros((1, 768), np.float32) if s.noimg else s.enc.img(np.asarray(o["agentview_image"], np.uint8)[None]); w = f if s.noimg else s.enc.img(np.asarray(o["robot0_eye_in_hand_image"], np.uint8)[None])
            x = np.concatenate([f[0], w[0], rawstate(o), goal_vec(sc, sc.eef())])
            if s.zero is not None: x[s.zero] = 0
            with torch.no_grad(): y = s.net((torch.as_tensor(x, dtype=torch.float32, device=s.enc.dev) - s.mu) / s.sd).reshape(CHUNK, 7).cpu().numpy()
            s.q = list(y)
        a = s.q.pop(0).copy(); a[6] = 1.0 if a[6] > 0 else -1.0; return np.clip(a, -1, 1)

def setup():
    os.environ.setdefault("MUJOCO_GL", "glfw")
    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    from t3lite import Enc, pick_dev
    dev = pick_dev(); return Enc(dev, text=False, img_size=126)

def shard_of(items, spec):
    if not spec: return items
    i, n = map(int, spec.split("/")); return items[i::n]

def teach(a):
    Scene.GN = a.goal_noise
    enc = None if a.noimg else setup()
    if a.noimg:
        os.environ.setdefault("MUJOCO_GL", "glfw")
        from compe.t3.register import _install_table_contact_guard
        _install_table_contact_guard()
        from t3lite import pick_dev
        class E: dev = pick_dev()
        enc = E
    stud = Student(a.head, enc) if a.head else None; rng = random.Random(a.seed * 7 + hash(a.shard) % 1000); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tasks = shard_of(sorted(Path(a.tasks).glob("*.bddl")), a.shard); nok = nall = nfr = 0
    solved = {re.sub(r"_\d+$", "", p.stem) for d in a.solved.split(",") if d for p in Path(d).glob("*.npz")}
    for bp in tasks:
        if solved and bp.stem[:120] not in solved: continue
        try: sc = Scene(bp)
        except BaseException as e: print("環境作成に失敗", bp.stem[:60], type(e).__name__, flush=True); continue
        for ep in range(a.eps):
            ep_id = a.seed * 1000 + ep; f_p = out / f"{bp.stem[:120]}_{ep_id}.npz"
            if f_p.exists(): continue
            try: sc.reset(ep_id)
            except BaseException as e: print("リセット失敗", bp.stem[:50], type(e).__name__, flush=True); continue
            if not sc.obj or sc.tgt is None: break
            T = Teacher(); driver = "teacher"; left = 10 ** 9
            if stud: driver = "student" if rng.random() > a.beta else "teacher"; left = rng.randint(8, 40)
            F, W, S, G, A = [], [], [], [], []; nall += 1
            while sc.t < MAXS and not sc.done:
                e = sc.eef(); ta = T.act(e, sc.op(), sc.tgt, float(sc.o["robot0_gripper_qpos"][0]), sc.o0)
                if sc.t % a.stride == 0:
                    if not a.noimg: F.append(np.asarray(sc.o["agentview_image"], np.uint8).copy()); W.append(np.asarray(sc.o["robot0_eye_in_hand_image"], np.uint8).copy())
                    S.append(rawstate(sc.o)); G.append(goal_vec(sc, e)); A.append(ta)
                sc.step(ta if driver == "teacher" else stud.act(sc)); left -= 1
                if left <= 0 and stud: driver = "student" if rng.random() > a.beta else "teacher"; left = rng.randint(8, 40)
            ok = sc.ok(); nok += ok
            if (ok or stud) and A:   # 先生だけの周は成功だけ。生徒が混じる周は解ける課題の全コマ(ラベルは今の状態への先生の答え)
                n = len(A); zf = np.zeros((n, 768), np.float16)
                ff = zf if a.noimg else np.concatenate([enc.img(np.stack(F[j:j + 32])) for j in range(0, n, 32)]).astype(np.float16); fw = zf if a.noimg else np.concatenate([enc.img(np.stack(W[j:j + 32])) for j in range(0, n, 32)]).astype(np.float16)
                np.savez_compressed(f_p, ff=ff, fw=fw, s=np.stack(S), g=np.stack(G), y=np.stack(A)[:, None].astype(np.float32)); nfr += n
            print(f"{bp.stem[:60]} ep{ep_id} 成功 {ok} 衝突 {sc.collided()} step {sc.t} 持ち上げ {sc.lift:.3f} | 累計 {nok}/{nall} コマ {nfr}", flush=True)
        sc.env.close()
    print("TEACH_DONE", a.shard, nok, nall, nfr, flush=True)

def train(a):
    from t3lite import pick_dev
    dev = pick_dev(); fs = [p for d in a.data.split(",") for p in sorted(Path(d).glob("*.npz"))]; X, Y, ti = [], [], []; names = {}
    for p in fs:
        z = np.load(p); X.append(np.concatenate([z["ff"].astype(np.float32), z["fw"].astype(np.float32), z["s"], z["g"]], 1)); Y.append(z["y"]); ti += [names.setdefault(re.sub(r"_\d+$", "", p.stem), len(names))] * len(z["y"])
    X = np.concatenate(X); Y = np.concatenate(Y); ti = np.array(ti); print(f"試行 {len(fs)} 課題 {len(names)} コマ {len(X)} 次元 {X.shape[1]}", flush=True)
    if a.noimg: X[:, :X.shape[1] - 8 - 20] = 0   # ★ 11/06 画像なしの対照(状態と目標だけ)
    zero = None
    if a.rel:   # ★ 11/06 絶対座標を消す(手先・向き・物と置き場所の絶対位置)。先生は相対だけで決まるのに、絶対があると課題を暗記できて課題外の誤差が 0.09→0.13 に悪化した
        b = X.shape[1] - 8 - 20; zero = np.r_[b:b + 6, b + 8 + 6:b + 8 + 12]; X[:, zero] = 0
    va = np.isin(ti, np.arange(0, len(names), 8)); mu = X[~va].mean(0); sd = X[~va].std(0) + 1e-6
    Xt = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=dev); Yt = torch.as_tensor(Y.reshape(len(Y), -1), device=dev); it = np.where(~va)[0]; iv = np.where(va)[0]
    net = make_head(X.shape[1], a.hidden).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4); steps = a.epochs * max(1, len(it) // a.batch); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    print("パラメータ", sum(p.numel() for p in net.parameters()), flush=True); rng = np.random.default_rng(0)
    for ep in range(a.epochs):
        rng.shuffle(it); net.train(); run = 0.0; n = 0
        for j in range(0, len(it) - a.batch + 1, a.batch):
            b = torch.as_tensor(it[j:j + a.batch], device=dev); l = (net(Xt[b] + a.noise * torch.randn_like(Xt[b])) - Yt[b]).abs().mean(); opt.zero_grad(); l.backward(); opt.step(); sch.step(); run += l.item(); n += 1
        if (ep + 1) % 5 == 0 or ep == a.epochs - 1:
            net.eval()
            with torch.no_grad(): v = (net(Xt[torch.as_tensor(iv, device=dev)]) - Yt[torch.as_tensor(iv, device=dev)]).abs().mean().item() if len(iv) else float("nan")
            print(f"  周 {ep + 1} 学習 {run / max(n, 1):.4f} 課題外 {v:.4f}", flush=True)
    torch.save(dict(net={k: v.cpu() for k, v in net.state_dict().items()}, mu=mu.astype(np.float32), sd=sd.astype(np.float32), d_in=X.shape[1], hidden=a.hidden, noimg=a.noimg, zero=zero), a.head); print("TRAIN_DONE", a.head, flush=True)

def evaluate(a):
    if a.qwen_json:
        Scene.QA = {}
        for r in json.load(open(a.qwen_json)):
            v = lambda k: (lambda m: [float(m.group(i)) / 1000 for i in (1, 2, 3)] if m else None)(re.search(rf'"{k}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', r["ans"]))
            if v("pick"): Scene.QA[(r["task"], r["ep"])] = (v("pick"), v("place"))
        print("Qwen の答え", len(Scene.QA), flush=True)
    Scene.GN = a.goal_noise; enc = setup(); stud = None if a.teacher else Student(a.head, enc); names = [l.strip() for l in open(a.list) if l.strip() and not l.startswith("#")]; rows = []; names = shard_of(names, a.shard)
    for n in names:
        bp = Path(a.bddl) / f"{n}.bddl"; ip = Path(a.init_dir) / f"{n}.pruned_init"; inits = torch.load(ip, weights_only=False) if ip.exists() else None
        sc = Scene(bp, inits)
        for ep in range(2):
            sc.reset(ep); T = Teacher(); T.z0 = float(sc.o0[2])
            if os.environ.get("RIM") and any(k in sc.obj for k in ("bowl", "plate")): T.rim = rim_of(sc)
            if stud: stud.q = []
            while sc.t < MAXS and not sc.done:
                if stud: ac = stud.act(sc)
                else: ac = T.act(sc.eef(), sc.op(), sc.tgt if sc.tgt is not None else sc.o0, float(sc.o["robot0_gripper_qpos"][0]), sc.o0)
                sc.step(ac)
                if os.environ.get("TRACE") and sc.t % 10 == 0:   # ★ 11/07 縁つまみの失敗を追う
                    ge = sc.op() + ([0, 0, GRASP_DZ] if T.rim is None else [T.rim[0][0], T.rim[0][1], T.rim[1] - 0.015])
                    print(f"  t{sc.t} e {np.round(sc.eef(), 3).tolist()} 的 {np.round(ge, 3).tolist()} 指 {sc.o['robot0_gripper_qpos'][0]:.4f} 物z {sc.op()[2]:.3f} 手 {np.round(ac[[0, 1, 2, 6]], 2).tolist()} 動 {[(k, round(v, 4)) for k, v in sc.disp.items() if v > 0.001]}", flush=True)
            rows.append(sc.row(ep)); print(f"{n[:60]} ep{ep} 成功 {sc.ok()} 衝突 {sc.collided()} step {sc.t} 持ち上げ {sc.lift:.3f} 最接近 {sc.eemin:.3f} | 累計 {sum(r['success'] for r in rows)}/{len(rows)}", flush=True)
        sc.env.close()
    json.dump(rows, open(a.out, "w"), ensure_ascii=False); print(f"EVAL_DONE 成功 {sum(r['success'] for r in rows)}/{len(rows)} 持ち上げ3cm {sum(r['lift'] > 0.03 for r in rows)} 5cm以内 {sum(r['ee_min'] < 0.05 for r in rows)} 衝突 {sum(r['collided'] for r in rows)}", flush=True)

ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["teach", "train", "eval"])
ap.add_argument("--tasks", default="work/t3lite/gtr_bddl"); ap.add_argument("--out"); ap.add_argument("--eps", type=int, default=4); ap.add_argument("--head"); ap.add_argument("--takeover", type=float, default=0.8); ap.add_argument("--stride", type=int, default=2); ap.add_argument("--seed", type=int, default=1); ap.add_argument("--shard", default="")
ap.add_argument("--data"); ap.add_argument("--hidden", type=int, default=512); ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch", type=int, default=512); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--noise", type=float, default=0.02)
ap.add_argument("--qwen-json", default=""); ap.add_argument("--rel", action="store_true"); ap.add_argument("--goal-noise", type=float, default=0.0); ap.add_argument("--noimg", action="store_true"); ap.add_argument("--beta", type=float, default=0.5); ap.add_argument("--solved", default=""); ap.add_argument("--teacher", action="store_true"); ap.add_argument("--list", default="work/evalcfg/t3_u40.txt"); ap.add_argument("--bddl", default="work/t3_u55"); ap.add_argument("--init-dir", default="work/t3_u55_init")
if __name__ == "__main__":
    a = ap.parse_args(); {"teach": teach, "train": train, "eval": evaluate}[a.cmd](a)
