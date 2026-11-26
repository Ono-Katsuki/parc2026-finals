#!/usr/bin/env python3
"""Track3（逆方向タスク）のデモを、手続き的方策で生成する。

    # 案A: 順方向デモの終端 sim state を初期状態にする
    python work/make_t3_demos.py --init-source endstate --limit 20

    # 案B: 逆転 BDDL から LIBERO に初期状態を作らせる（配布 T3 と同じ作り方）
    python work/make_t3_demos.py --init-source bddl --limit 20

## 全体の流れ
```
逆転 BDDL（gen_reverse_bddl.py で生成）を suite として登録
  → 初期状態（案A: 保存済み終端 state / 案B: BDDL 由来）
  → ScriptedPickPlace で解く（特権情報: 物体姿勢と目標領域の site 座標）
  → env が返す done（= BDDL の goal 判定）で検証
  → 成功したものだけ観測と行動を npz に保存 → 蒸留の教師データ
```

## なぜ手続き的方策か
Track3 は全モデルが 0.000 で、ロールアウトから成功例を拾えない。
規約 p.27 が scripted policy によるデータ生成を明示的に許可している
（禁止は**提出モデル**への手続き的プランナー組込み）。
"""
from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import pathlib
from pathlib import Path

import random as _pyrandom
import zlib

import numpy as np

R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R))
sys.path.insert(0, str(R / "work"))


def jpg(img: np.ndarray) -> bytes:
    from PIL import Image
    b = io.BytesIO()
    Image.fromarray(np.asarray(img, dtype=np.uint8)).save(b, "JPEG", quality=85)
    return b.getvalue()


def auto_grasp_pose(env, obs, obj_name, yaw0):
    """物体の**実際の置かれ方**から掴み姿勢を計算する。

    表（探索/採取）はどちらも「よくある置かれ方」を前提にした静的な値で、
    トレイの中で横倒しになった缶や、棚の上に立った本には合わない
    （実測: スープ缶←トレイは 110 試行全部が弾き飛ばし、本←棚天板は
    38/40 が運搬中に滑り抜け）。姿勢は BDDL ごとに決定的なので、
    reset 直後に読んで計算すれば毎回正しい向きが出る。

    規則: 水平に近い本体軸（|世界z成分| < 0.7）のうち**最小半径の軸**に
    沿って指を閉じる。本なら厚み(2.8cm)方向、横倒しの缶なら胴の直交方向。
    手首角と指の閉じ軸の対応規約が不明なので yaw と yaw+π/2 の両方を返し、
    シミュレータに選ばせる。"""
    q = np.asarray(obs.get(f"{obj_name}_quat", [0, 0, 0, 1.0]), np.float64)
    x, y, z, w = q
    R = np.array([[1-2*(y*y+z*z), 2*(x*y-z*w),   2*(x*z+y*w)],
                  [2*(x*y+z*w),   1-2*(x*x+z*z), 2*(y*z-x*w)],
                  [2*(x*z-y*w),   2*(y*z+x*w),   1-2*(x*x+y*y)]])
    m = env.sim.model
    half = np.zeros(3)
    for gi in range(m.ngeom):
        bn = m.body_id2name(m.geom_bodyid[gi]) or ""
        if bn.startswith(obj_name) and m.geom_type[gi] == 6:   # 6 = box
            half = np.maximum(half, np.asarray(m.geom_size[gi]))
    if half.max() <= 0:
        return []
    cands = []
    for ai in np.argsort(half):        # 半径が小さい軸から
        ax = R[:, ai]
        if abs(ax[2]) > 0.7:           # ほぼ鉛直の軸は指で閉じられない
            continue
        yaw_close = float(np.arctan2(ax[1], ax[0]))
        for dyaw in (0.0, np.pi / 2):
            yw = yaw_close + dyaw - yaw0
            yw = (yw + np.pi / 2) % np.pi - np.pi / 2   # グリッパ対称で最小化
            for dz in (0.0, 0.02, -0.02):
                cands.append({"r": 0.0, "theta": 0.0, "dz": dz, "yaw": float(yw)})
        break                          # 最小の水平軸だけ使う
    return cands


def obj_of_interest(bddl_text: str) -> set[str]:
    m = re.search(r"\(:obj_of_interest(.*?)\)", bddl_text, re.S)
    return set(m.group(1).split()) if m else set()


def goal_object_and_region(bddl_text: str) -> tuple[str, str] | None:
    m = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", bddl_text, re.S)
    if not m:
        return None
    g = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", m.group(1), re.I)
    return g[0] if g else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_gen"))
    ap.add_argument("--init-source", choices=["endstate", "bddl"], default="bddl")
    ap.add_argument("--endstate-dir", default=str(R / "work/t3_initstates"))
    ap.add_argument("--out", default=str(R / "work/pool_t3"))
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--pattern", default="", help="ファイル名にこの文字列を含むものだけ")
    ap.add_argument("--shard", default="", help="i/n 形式。タスクを n 分割して i 番目だけ")
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=300)
    a = ap.parse_args()

    os.environ.setdefault("MUJOCO_GL", "glfw")
    # ★★ 配布 register_t3 の contact guard を入れる。
    #   これが無いと `On 物体 机の領域` は **グリッパが空中で掴んだままでも成立**し、
    #   「置いていないのに成功」が量産される（実測: 364本中356本=97.8% が
    #   最終ステップでグリッパを閉じたまま終わっていた）。
    #   公式評価では 1 本も成功にならない嘘のデモだった。
    sys.path.insert(0, str(pathlib.Path.home() / "dev/PARC2026_final"))
    try:
        from compe.t3.register import _install_table_contact_guard
        _install_table_contact_guard()
        print("★ contact guard を有効化（公式と同じ成功判定）")
    except Exception as e:
        print(f"★★ contact guard を入れられない: {type(e).__name__}: {e}")
        raise SystemExit(1)
    from libero.libero.envs import OffScreenRenderEnv
    from scripted_pick_place import ScriptedPickPlace, grasp_offset_for, Phase

    class DropRepick:
        """棚天板の型: 縁から**意図的に落とし**、机の上から拾い直す2段方策。
        薄いつまみで長距離を運ぶと途中で滑り抜ける（実測: 運べた25件中16件が
        移送中に落下、落下地点が 0.51/0.37m に固まる）。落とす場所を縁の前に
        固定してしまえば、後半は実績のある机上ピックに帰着する。"""
        def __init__(self, p1, p2, settle=35):
            self.p1, self.p2, self.settle = p1, p2, settle
            self.stage, self._n = 0, 0
        @property
        def phase(self):
            if self.stage == 0: return "A:" + self.p1.phase
            if self.stage == 1: return "落下待ち"
            return self.p2.phase
        @property
        def finished(self):
            return self.stage == 2 and self.p2.finished
        def act(self, ee, obj, tgt, quat):
            if self.stage == 0:
                a = self.p1.act(ee, obj, tgt, quat)
                if self.p1.phase in (Phase.MOVE_ABOVE_TARGET, Phase.PLACE,
                                     Phase.RELEASE, Phase.DONE):
                    self.stage = 1
                return a
            if self.stage == 1:   # 指を開いて落とし、静定を待つ
                self._n += 1
                if self._n > self.settle: self.stage = 2
                return np.array([0, 0, 0, 0, 0, 0, -1.0], np.float32)
            return self.p2.act(ee, obj, tgt, quat)
    # ★★ 把持姿勢は search_grasp.py が sim で実際に持ち上がることを確かめた表。
    #   無い物体だけ旧オフセット（運搬中の統計）へフォールバックする。
    try:
        GPOSE = json.loads((R / "work/grasp_poses.json").read_text())
    except Exception:
        GPOSE = {}
    print(f"把持姿勢の表 {len(GPOSE)} 物体")
    # ★★ 採取表: 順方向の**成功軌跡**から読んだ掴み姿勢（work/harvest_grasp.py）。
    #   置き場に載せた瞬間の (obj-ee) がそのまま逆転タスクの掴み姿勢になる。
    #   総当たり探索と違い ①実際に成功した掴み方 ②ベース方策が出せる手首角
    #   （23型中17型が |yaw|<0.25rad）という保証が付く。型ごとに複数本を
    #   メドイド順で持ち、戦略群の先頭に置く。
    try:
        HPOSE = json.loads((R / "work/grasp_poses_harvested.json").read_text())
    except Exception:
        HPOSE = {}
    SRC = os.environ.get("PARC_POSE_SRC", "auto")   # auto / harvest / search
    if SRC == "search":
        HPOSE = {}
    print(f"採取した把持姿勢の表 {len(HPOSE)} 型 / 出典 {SRC}")

    _all = sorted(Path(a.bddl_dir).glob("*.bddl"))
    if a.pattern:
        _all = [p for p in _all if a.pattern in p.stem]
    # ★ 手首回転が要らない型だけに絞る。回転指令は正規化後 12.9σ に達し、
    #   損失を独占して並進の学習を潰す（実測: 回転の 11.95% が 5σ 超、
    #   人手プールは 0.00%）。回転を絞ると成功率が 42%→8% に落ちるので、
    #   制御でなく **姿勢の選択** で回避する。
    if os.environ.get("PARC_YAW0_ONLY") == "1":
        import re as _re
        kinds = {l.strip() for l in
                 open("/tmp/small_yaw_kinds.txt").read().splitlines() if l.strip()}
        def _ok(p):
            m = _re.match(r"rev_([a-z0-9_]+?)__([a-z0-9_]+?)__", p.stem)
            if not m: return False
            return (f"{m.group(1)}__{m.group(2)}" in kinds) or (m.group(1) in kinds)
        _all = [p for p in _all if _ok(p)]
        print(f"yaw≈0 の型だけに限定: {len(_all)} 件")
    # ★ 先頭 N 本だと **ソート順の偏り**（KITCHEN だけ、同じ物体だけ）を測ってしまう。
    #   等間隔に間引いて全体を代表させる。
    if a.limit and a.limit < len(_all):
        idx = [round(i * (len(_all) - 1) / (a.limit - 1)) for i in range(a.limit)]
        bddls = [_all[i] for i in sorted(set(idx))]
    else:
        bddls = _all
    if a.shard:
        _i, _n = (int(x) for x in a.shard.split("/"))
        bddls = bddls[_i::_n]
        print(f"シャード {_i}/{_n}: {len(bddls)} 件")
    print(f"逆転 BDDL {len(bddls)} 件 / 初期状態の供給源 = {a.init_source}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    NOISE = float(os.environ.get("PARC_NOISE", "0") or 0)
    n_try = n_ok = 0
    diag = []
    for bi, bp in enumerate(bddls, 1):
        text = bp.read_text()
        gr = goal_object_and_region(text)
        if gr is None:
            print(f"[{bi}] goal を読めない: {bp.name[:50]}"); continue
        obj_name, region_name = gr
        lang = re.search(r"\(:language\s+(.*?)\)\s*\n", text, re.S)
        lang = lang.group(1).strip() if lang else ""

        try:
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=128,
                                     camera_widths=128)
        except Exception as e:
            print(f"[{bi}] 環境作成に失敗 {type(e).__name__}: {str(e)[:60]}"); continue

        # ★ 単一の戦略では物体ごとの幾何差を吸収できない（実測: xy_align で
        #   モカポットは掴めるようになるがワインボトルは悪化）。**総当たりで当てて
        #   env の done が立ったものだけ残す**。検証がタダなので品質は担保される。
        # ★ 実測（160 試行）: xy_align=False は移動量の中央値 1mm＝**掴めていない**。
        #   物体別オフセットの水平成分は順方向デモの傾いた把持の反映で、真下に
        #   降ろす本方策には有害だった。掴める形（真上から）に固定し、残る自由度は
        #   解放高さだけにする。検証は env の done でタダなので総当たりでよい。
        # ★★ 鍵は (物体, 置き場)。同じ物体でも置き場で最適な掴み方が違う
        #   （実測: ketchup は籠 88%% / トレイ 38%%、chocolate_pudding は戸棚 100%% /
        #   トレイ 0%%、black_book はキャディ区画で 0%%）。容器の中は縁を避けるため
        #   半径を小さく・高さを物体中心に取る必要がある。
        _mk = re.match(r"rev_([a-z0-9_]+?)__([a-z0-9_]+?)__", bp.stem)

        def _lookup(tbl):
            """(物体, 置き場) → 物体 → 連番を落とした物体、の順に引く。
            置き場は領域名（..._contain_region 等）を落として本体名で照合する。"""
            if _mk:
                o, h = _mk.group(1), _mk.group(2)
                v = tbl.get(f"{o}__{h}")
                if v is not None:
                    return v
                hb = re.sub(r"_(contain|top|bottom|cook|heating)_(region|side)$", "", h)
                v = tbl.get(f"{o}__{hb}")
                if v is not None:
                    return v
                # 置き場の**族**で引く（籠とトレイ、棚天面と戸棚天面は同じ掴み方）
                for k, vv in tbl.items():
                    if k.startswith(f"{o}__"):
                        return vv
                ob = re.sub(r"_\d+$", "", o)
                for k, vv in tbl.items():
                    if re.sub(r"_\d+$", "", k.split("__")[0]) == ob:
                        return vv
            return None

        # ★ 採取表を先に引く。無い型だけ探索表に落ちる
        hp = _lookup(HPOSE)
        if isinstance(hp, dict):
            hp = [hp]
        gp = GPOSE.get(f"{_mk.group(1)}__{_mk.group(2)}") if _mk else None
        if gp is None:
            gp = GPOSE.get(obj_name)
        if gp is None:   # moka_pot_2 は moka_pot_1 と同じメッシュ。連番を落として引く
            _b = re.sub(r"_\d+$", "", obj_name)
            gp = next((v for k, v in GPOSE.items()
                       if re.sub(r"_\d+$", "", k) == _b), None)
        # ★ 容器の中から取り出す型は縁を抜けきるまで垂直に上げる。
        #   above(8cm) では抜けきらず、横移動で縁に引っかかる。
        #   （分岐の中で定義していたので、モードによっては未定義になっていた）
        _lift = 0.20 if "contain_region" in bp.stem else None

        if gp is None and not hp:   # どちらの表にも無い物体は従来の型で試す
            STRATEGIES = [{"xy_align": True, "place_dz": d} for d in
                          (0.01, 0.03, 0.06, 0.10)]
        else:
            # ★ 設置は「接地を見てから離す」を先に試す（高さの当てずっぽうを避ける）。
            #   通らない形もあるので固定高さも残し、env の done で選ばせる。
            import os as _os
            # ★ A/B は **1 戦略ずつ**にする。片方だけ試行回数が多いと
            #   設置方式でなく試行回数の差を測ってしまう。
            _m = _os.environ.get("PARC_PLACE_MODE", "")
            if _m == "only_dz":
                STRATEGIES = [{"grasp_pose": gp, "place_dz": 0.03}]
            elif _m == "only_contact":
                STRATEGIES = [{"grasp_pose": gp, "place_dz": 0.02,
                               "place_mode": "contact"}]
            elif _m == "dz":
                STRATEGIES = [{"grasp_pose": gp, "place_dz": d} for d in
                              (0.01, 0.03, 0.06, 0.10)]
            else:
                # ★ A/B（同一60タスク・1戦略ずつ）: 接地検出 21/60・固定高さ 21/60 で
                #   成功率は互角だが **勝つタスクが重ならない**（接地専用4 / 固定専用5）。
                #   和集合は 25/60 なので両方を戦略群に残す。
                # ★ 容器の中から取り出す型は縁を抜けきるまで垂直に上げる。
                #   above(8cm) では抜けきらず、横移動で縁に引っかかる。
                STRATEGIES = [{"grasp_pose": gp, "place_dz": 0.02, "place_mode": "contact"},
                              {"grasp_pose": gp, "place_dz": 0.01},
                              {"grasp_pose": gp, "place_dz": 0.03},
                              {"grasp_pose": gp, "place_dz": 0.06},
                              {"grasp_pose": gp, "place_dz": 0.10}]
                # ★ 上に棚板がある区画（bottom_region 50件/862）は真上から届かない
                #   （降下残 6〜15cm、到達 1/36）。正面接近を 3 段階で試したが解けず:
                #     ①平行移動だけ            → 移動 0.011m（グリッパが真下を向いたまま）
                #     ②手首の pitch 制御を追加 → 移動 0.002m（狙いが物体の上の空間）
                #     ③狙いを物体中心の手前へ  → 移動 0.011m、最大 2.23m＝**弾き飛ばし**
                #   逆運動学まで踏み込まないと収束しない。5.8% に対して割に合わないので
                #   通常の戦略群で扱う（真上接近でも 1/25 は通る）。コードは残してある。
        # ★★ 実行時計算の掴み姿勢（PARC_AUTO_YAW=1）。表より前に試す。
        _auto_on = os.environ.get("PARC_AUTO_YAW", "0") == "1"
        # ★ 採取した掴み姿勢を戦略群の先頭に置く。探索表の候補は後ろに残すので、
        #   採取表が外した型でも従来通り拾える（純粋な上積みになる）。
        if hp:
            _h = [{"grasp_pose": g, "place_dz": 0.02, "place_mode": "contact"}
                  for g in hp[:3]]
            _h += [{"grasp_pose": hp[0], "place_dz": d} for d in (0.01, 0.03, 0.06)]
            STRATEGIES = _h + (STRATEGIES if SRC != "harvest" else [])

        # ★ A/B は 1 戦略ずつにする。片方だけ候補が多いと、姿勢の質でなく
        #   試行回数の差を測ってしまう（設置方式の A/B で踏んだ罠と同じ）。
        if os.environ.get("PARC_ONE_STRAT") == "1":
            STRATEGIES = STRATEGIES[:1]
        # ★★ 学習用の痩せた戦略群（PARC_LEAN=1）。v4 の学習は holdout 2% で、
        #   デモ(34%)との差の有力候補が**多峰性**（同じ型に最大11戦略が混在し、
        #   模倣が平均化で崩れる）。型ごとに勝ち筋を絞り、行動の一貫性を上げる。
        #   歩留まりは下がる（全戦略の和集合36% > 1戦略15%）が、それは
        #   エピソード数を増やして補う。
        if os.environ.get("PARC_LEAN") == "1":
            _lean = []
            if hp:
                _lean.append({"grasp_pose": hp[0], "place_dz": 0.02,
                              "place_mode": "contact"})
                _lean.append({"grasp_pose": hp[0], "place_dz": 0.03})
            if gp is not None:
                _lean.append({"grasp_pose": gp, "place_dz": 0.02,
                              "place_mode": "contact"})
                _lean.append({"grasp_pose": gp, "place_dz": 0.03})
            if _lean:
                STRATEGIES = _lean[:4]

        # ★ 探索用: ぶら下げ運び（PARC_DRAG=引き距離 m）。棚天板の本の型。
        _drag = float(os.environ.get("PARC_DRAG", "0") or 0)
        if _drag:
            # 前段=縁つまみ or 押し付け引きずり（dz<0 は上面に押し付けて摩擦で引く）
            _edge = [{"r": 0.05, "theta": 3.14159, "dz": 0.0, "yaw": 0.0},
                     {"r": 0.05, "theta": 3.14159, "dz": 0.0, "yaw": 1.57},
                     {"r": 0.08, "theta": 3.14159, "dz": 0.0, "yaw": 1.57},
                     {"r": 0.03, "theta": 3.14159, "dz": -0.04, "yaw": 0.0},
                     {"r": 0.05, "theta": 3.14159, "dz": -0.04, "yaw": 1.57}]
            _rp = (hp[0] if hp else gp)   # 後段: 机上の拾い直し用の姿勢
            if "book" in obj_name:
                # ★ 実測(プローブ): 本は落ちずに**縁で直立に立つ**(長軸がworld-zと
                #   一致、中心z1.112)。立った本の上端は薄さ2cmの縁が上を向き、
                #   可動域の天井より上から確実につまめる。後段は「立った本の
                #   上端」を狙う。実際に落ちて平置きになった場合の保険に
                #   採取表の姿勢も1つ残す。
                _edge = [{"r": 0.05, "theta": 3.14159, "dz": 0.0, "yaw": 1.57},
                         {"r": 0.03, "theta": 3.14159, "dz": -0.04, "yaw": 0.0}]
                _rps = [{"r": 0.0, "theta": 0.0, "dz": 0.06, "yaw": 0.0},
                        {"r": 0.0, "theta": 0.0, "dz": 0.06, "yaw": 1.57},
                        {"r": 0.0, "theta": 0.0, "dz": 0.09, "yaw": 1.57},
                        _rp]
                STRATEGIES = [{"chain_drag": _drag, "drag_pose": _e,
                               "grasp_pose": _r2, "place_dz": 0.02,
                               "place_mode": "contact"}
                              for _e in _edge for _r2 in _rps]
            else:
                STRATEGIES = [{"chain_drag": _drag, "drag_pose": _e,
                               "grasp_pose": _rp, "place_dz": 0.02,
                               "place_mode": "contact"}
                              for _e in _edge]
        # ★ 探索用: 把持 dz を全戦略に一括加算する（PARC_DZ_OFF, m 単位）
        _dzo = float(os.environ.get("PARC_DZ_OFF", "0") or 0)
        if _dzo:
            for _s in STRATEGIES:
                _g = _s.get("grasp_pose")
                if isinstance(_g, dict):
                    _g = dict(_g); _g["dz"] = float(_g.get("dz", 0.0)) + _dzo
                    _s["grasp_pose"] = _g
        eps = []
        for ep in range(a.episodes):
            n_try += 1
            try:
                # ★★ 乱数はプロセス内で **共有**されている。あるタスクで step 数が
                #   変わると、同じシャードの**後続タスクの初期状態がずれる**。
                #   実測: lift_h（容器型しか触らない）の A/B で、触れないはずの
                #   型が 13/74 も反転した＝A/B の雑音床が約 11%。
                #   タスク名から種を作って履歴から独立させる。
                _sd = (zlib.crc32(bp.stem.encode()) + ep) % (2 ** 31)
                np.random.seed(_sd)
                _pyrandom.seed(_sd)
                obs = env.reset()
                dim = env.robots[0].action_dim
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
                # ★★ 容器の中に置く初期状態は、LIBERO のサンプラが物体を縁に
                #   食い込ませて生成することがある（実測: スープ缶←トレイは
                #   ロボット静止のまま 30step で床へ弾かれ z=0.037。110 試行の
                #   全滅はすべてこれで、掴み方の問題ですらなかった。init の
                #   記述順を公式に合わせても直らない）。容器の中心へ直立で
                #   置き直してから始める。公式試験は正しい init を同梱するので
                #   条件はむしろ揃う。
                if os.environ.get("PARC_FIX_CONTAIN", "1") == "1" and _mk                         and "contain_region" in bp.stem:
                    _holder = re.sub(r"_(contain)_(region)$", "",
                                     _mk.group(2)) if False else _mk.group(2)
                    _holder = re.sub(r"_contain_region$", "", _holder)
                    _hp = obs.get(f"{_holder}_pos")
                    _jn = f"{obj_name}_joint0"
                    try:
                        _adr = env.sim.model.get_joint_qpos_addr(_jn)
                        if _hp is not None:
                            _q = env.sim.data.qpos.copy()
                            _q[_adr[0]:_adr[0] + 3] = [_hp[0], _hp[1],
                                                       float(_hp[2]) + 0.06]
                            _q[_adr[0] + 3:_adr[0] + 7] = [1, 0, 0, 0]  # wxyz 直立
                            env.sim.data.qpos[:] = _q
                            env.sim.data.qvel[:] = 0
                            env.sim.forward()
                            for _ in range(40):
                                obs, _, _, _ = env.step(np.zeros(dim))
                            _oz = float(np.asarray(obs[f"{obj_name}_pos"])[2])
                            if _oz < float(_hp[2]) - 0.10:
                                print("    置き直しても落下する。タスクを飛ばす")
                                break
                    except Exception as _e:
                        print(f"    置き直し失敗 {type(_e).__name__}: {str(_e)[:50]}")
                # 目標領域の座標（site）
                try:
                    tgt = np.asarray(env.sim.data.get_site_xpos(region_name)).copy()
                except Exception:
                    print(f"    領域 {region_name} の座標が引けない"); break
                done = False
                front = wrist = states = acts = None
                base_state = np.asarray(env.sim.get_state().flatten()).copy()
                # ★★ 衝突は採点の**二値ゲート**。ハードコードで False にしていたので
                #   衝突デモが教師に混ざる。公式 pipeline/rollout.py と同じ定義で測る:
                #   obj_of_interest 以外の物体の初期位置からの L1 変位が 1mm 超で衝突。
                ooi = obj_of_interest(text)
                init_pos = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                            if k.endswith("_pos") and not k.startswith("robot0")
                            and not k.endswith("_to_robot0_eef_pos")
                            and k[:-4] not in ooi}
                obj_start = np.asarray(obs.get(f"{obj_name}_pos", np.zeros(3))).copy()
                _strats = STRATEGIES
                if _auto_on:
                    _yaw0 = 0.0
                    _qe = obs.get("robot0_eef_quat")
                    if _qe is not None:
                        _xe, _ye, _ze, _we = np.asarray(_qe, np.float64)
                        _yaw0 = float(np.arctan2(2 * (_we * _ze + _xe * _ye),
                                                 1 - 2 * (_ye * _ye + _ze * _ze)))
                    _ag = auto_grasp_pose(env, obs, obj_name, _yaw0)
                    _pre = [{"grasp_pose": g, "place_dz": d}
                            for g in _ag[:6] for d in (0.02, 0.06)]
                    _strats = _pre + STRATEGIES
                for st in _strats:
                    # 戦略ごとに同じ初期状態から試す
                    env.sim.set_state_from_flattened(base_state)
                    env.sim.forward()
                    # ★ horizon(1000) は戦略をまたいで累積する。timestep を戻さないと
                    #   4 戦略 x 300 step で done が立ち、次の step が ValueError になる。
                    env.env.timestep = 0
                    env.env.done = False
                    obs, _, _, _ = env.step(np.zeros(dim))
                    if st.get("chain_drag"):
                        _p1 = ScriptedPickPlace(grasp_rel=grasp_offset_for(obj_name),
                                                grasp_pose=st.get("drag_pose"),
                                                place_dz=0.02,
                                                drag=st["chain_drag"])
                        _p2 = ScriptedPickPlace(grasp_rel=grasp_offset_for(obj_name),
                                                grasp_pose=st.get("grasp_pose"),
                                                place_dz=st["place_dz"],
                                                place_mode=st.get("place_mode", "dz"),
                                                lift_h=_lift)
                        pol = DropRepick(_p1, _p2)
                    else:
                        pol = ScriptedPickPlace(grasp_rel=grasp_offset_for(obj_name),
                                            xy_align=st.get("xy_align", False),
                                            grasp_pose=st.get("grasp_pose"),
                                            place_dz=st["place_dz"],
                                            place_mode=st.get("place_mode", "dz"),
                                            approach=st.get("approach", "top"),
                                            lift_h=_lift,
                                            drag=st.get("drag", 0.0))
                    front, wrist, states, acts = [], [], [], []
                    done = False
                    max_disp = {}
                    # ★ 「運んだが置けず」を **落とした / 別の場所へ置いた** に割る。
                    #   残距離だけでは区別できず、対処が選べない。
                    _zmax = -9.9          # 物体が到達した最高点
                    _near = 9.9           # 目標へ最も近づいた距離
                    for t in range(a.max_steps):
                        ee = np.asarray(obs["robot0_eef_pos"])
                        op = np.asarray(obs.get(f"{obj_name}_pos", ee))
                        act = pol.act(ee, op, tgt,
                                      obs.get("robot0_eef_quat")).astype(np.float32)
                        front.append(jpg(obs["agentview_image"]))
                        wrist.append(jpg(obs["robot0_eye_in_hand_image"]))
                        states.append(np.concatenate([
                            np.asarray(obs["robot0_eef_pos"], np.float32),
                            np.asarray(obs["robot0_eef_quat"], np.float32),
                            np.asarray(obs["robot0_gripper_qpos"], np.float32)]))
                        acts.append(act)
                        # ★ DART式ノイズ注入(PARC_NOISE=σ): 実行だけを乱し、
                        #   ラベルには制御器の正しい行動を残す。制御器は毎step
                        #   リプランする閉ループなので、乱された状態からの
                        #   **復帰行動がデモに入る**。決定的デモの「針の細さ」
                        #   (方策が少し逸れると分布外で崩壊)への対処。
                        if NOISE > 0:
                            _ae = act.copy()
                            _ae[:6] += np.random.normal(0, NOISE, 6).astype(np.float32)
                            _ae = np.clip(_ae, -1.0, 1.0)
                        else:
                            _ae = act
                        obs, _, done, _ = env.step(_ae)
                        _o2 = np.asarray(obs.get(f"{obj_name}_pos", ee))
                        _zmax = max(_zmax, float(_o2[2]))
                        _near = min(_near, float(np.linalg.norm(_o2 - tgt)))
                        for _n, _p0 in init_pos.items():
                            _c = obs.get(_n + "_pos")
                            if _c is None: continue
                            _d = float(np.sum(np.abs(np.asarray(_c) - _p0)))
                            if _d > max_disp.get(_n, 0.0): max_disp[_n] = _d
                        if done:
                            break
                        # ★ 相が全部終わった後は物体が静定するまでだけ待つ。
                        #   放置すると末尾 100 step が「上へ動くだけ」の行動になり、
                        #   教師データとして有害。
                        if pol.finished:
                            n_after = getattr(pol, "_after", 0) + 1
                            pol._after = n_after
                            if n_after > 30:
                                break
                    # ★ 失敗の理由を集計するための記録（相・最終距離・移動量）
                    _op = np.asarray(obs.get(f"{obj_name}_pos", np.zeros(3)))
                    diag.append({"task": bp.stem, "strategy": st,
                                 "phase": pol.phase, "done": bool(done),
                                 "obj_to_target": float(np.linalg.norm(_op - tgt)),
                                 "moved": float(np.linalg.norm(_op - obj_start)),
                                 # 終了時に指の中にあるか（大きければ落としている）
                                 "ee_to_obj": float(np.linalg.norm(
                                     np.asarray(obs["robot0_eef_pos"]) - _op)),
                                 "lift": round(float(_zmax - obj_start[2]), 4),
                                 "nearest": round(_near, 4),
                                 "steps": len(acts)})
                    collided = any(d > 0.001 for d in max_disp.values())
                    # ★ **どの物体に当てたか**を残す。衝突は全部終盤（設置11/解放3/移送2、
                    #   接近・降下・把持は 0）で起きており、原因は「机に戻すときに
                    #   隣の物体へ当てる」形と分かっている。相手が分かれば対処が選べる。
                    if max_disp:
                        _n, _d = max(max_disp.items(), key=lambda kv: kv[1])
                        diag[-1]["hit"] = _n
                        diag[-1]["hit_disp"] = round(_d, 4)
                    if done and collided:
                        # 目標は達成したが備品を動かしている＝本番なら 0 点のデモ
                        done = False
                        diag[-1]["collided"] = True
                    if done:
                        break   # ★ 最初に成功した戦略を採用
                if done:
                    n_ok += 1
                    _sig = dict(st)
                    if isinstance(_sig.get("grasp_pose"), dict):
                        _sig["grasp_pose"] = {k: round(float(v), 4)
                                              for k, v in _sig["grasp_pose"].items()}
                    eps.append({"ep": ep, "strategy": _sig, "steps": len(acts),
                                "front": front, "wrist": wrist,
                                "state": np.stack(states), "action": np.stack(acts)})
            except Exception as e:
                print(f"    実行に失敗 {type(e).__name__}: {str(e)[:60]}")
        env.close()

        if eps:
            packs = {}
            for i, e in enumerate(eps):
                packs[f"front_{i}"] = np.frombuffer(
                    b"".join(len(x).to_bytes(4, "little") + x for x in e["front"]), np.uint8)
                packs[f"wrist_{i}"] = np.frombuffer(
                    b"".join(len(x).to_bytes(4, "little") + x for x in e["wrist"]), np.uint8)
                packs[f"state_{i}"] = e["state"]
                packs[f"action_{i}"] = e["action"]
            np.savez_compressed(out / f"{bp.stem}.npz",
                meta=json.dumps({"task_id": bp.stem, "category": "Track3 Reversal",
                                 "instruction": lang, "kind": "scripted_reverse",
                                 "goal_object": obj_name, "goal_region": region_name,
                                 "episodes": [{"seed": e["ep"], "success": True,
                                               "collided": False, "steps": e["steps"]}
                                              for e in eps]}), **packs)
        print(f"[{bi}/{len(bddls)}] {bp.stem[:52]} 成功 {len(eps)}/{a.episodes} "
              f"（累計 {n_ok}/{n_try} = {100*n_ok/max(1,n_try):.0f}%）", flush=True)

    print(f"\n生成 {n_ok}/{n_try} 本成功 ({100*n_ok/max(1,n_try):.0f}%) → {out}")
    if diag:
        from collections import Counter
        n_col = sum(1 for d in diag if d.get("collided"))
        print(f"  衝突で棄却 {n_col} 試行")
        fail = [d for d in diag if not d["done"]]
        print(f"\n失敗 {len(fail)} 試行の内訳")
        print("  終了時の相:", dict(Counter(d["phase"] for d in fail).most_common()))
        mv = np.asarray([d["moved"] for d in fail])
        print(f"  物体の移動量: 5cm未満(掴めていない) {100*(mv<0.05).mean():.0f}% / "
              f"20cm以上(運んだが置けず) {100*(mv>0.20).mean():.0f}%")
        near = np.asarray([d["obj_to_target"] for d in fail])
        print(f"  目標までの残距離: 中央値 {np.median(near):.3f}m / 5cm以内 {100*(near<0.05).mean():.0f}%")
        import json as _j
        Path(a.out).mkdir(parents=True, exist_ok=True)
        (Path(a.out) / "_diag.json").write_text(_j.dumps(diag, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
