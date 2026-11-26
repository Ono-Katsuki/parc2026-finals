#!/usr/bin/env python
"""★ 10/05 賢い先生 v1: 40 基タスク全部(ユーザーの指示)。

v0(掴んで 1 か所に置く・spatial/object だけ)を、何段かの動作(2 つ置く・置いてから閉める・つけてから置く・開けてから入れる)と
関節(引き出し・電子レンジの扉・コンロのつまみ)・押す(お皿)に広げる。
  * 区間の並び: 人手デモ(hphase/<stem>.npz、tv1_human.py)を区間に分け(tv1_phases.segment)、いちばん多い並びを使う。
    いまの場面で済んでいる区間(述語が真・関節が人手の終わりの値)は飛ばす。
  * 区間の動き: 人手の手先の軌道(位置・向き)を、基準(掴む物 / 行き先 / 関節の固定物)の座標に合わせて閉ループで追う(tv1_track)。
    区間の間は上がって真上から降りる。候補 = 人手デモ 1 本ずつ。区間ごとに状態を写し、通った候補で次へ(貪欲)。
  * 引き継ぐ時点 t0: R1 の記録を最後まで再生し、衝突した時点(無ければ最後に述語が進んだ後の最初の閉じ)から back だけ戻る。
  * 採用 = 全部の目標が真(env の done)∧ 非対象物の変位 ≤ 1mm ∧ t0 + 先生の step ≤ 300。出力は v0 と同じ形(build_teacher_pairs がそのまま読める)。
  ./venv/bin/python work/teacher/teacher_v1.py --stems "KITCHEN_SCENE6" --per-base 4 --backs 25 --out work/teacher/v1_test
"""
from __future__ import annotations
import argparse, io, json, os, random, sys, time
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tv1_common import (R, STEMS, UNSOLV, Envs, base_env, goal_states, pred_status, joint_states, Snap,  # noqa: E402
                        nonint_p0, stem_for, family, anchor_pose)
from tv1_phases import load as load_h, segment  # noqa: E402
from tv1_track import track, transit, track_ff, transit_smooth, to_rel, to_world, yaw_R, full_R, rate_limit, RATE_TR0, RATE_RO0  # noqa: E402
from robosuite.utils import transform_utils as T  # noqa: E402
sys.path.insert(0, str(R / "work"))
from rh_official import Rec  # noqa: E402
from PIL import Image  # noqa: E402
sys.path.insert(0, str(R / "oft"))
from convert_data import jpeg_list  # noqa: E402
# ★ rh_official は PARC2026_final を sys.path の先頭に入れる → pipeline / compe を final 側から読み T1 のタスク登録が空振りする(v0 と同じ罠)
sys.path[:] = [q for q in sys.path if "PARC2026_final" not in q]
sys.path.insert(0, str(R))

HP = R / "work/teacher/hphase"
POOLS = ["pool_mac_t12", "pool_mac_t12_rb", "pool_mac_t12_deep"]
RULERS = ["t2_tasks.txt", "t1_ruler_tasks.txt", "t2b_tasks.txt", "t1b_tasks.txt", "t1_tasks.txt", "t2col_tasks.txt", "t2colB_tasks.txt"]
MAXS = 300
FF = os.environ.get("TV1_FF", "1") == "1"
# ★ 10/05 夜 候補の順(ユーザーの指示、文献: MimicGen の姿勢の最近傍・RL's Razor = 基底に近いラベルほど忘れにくい)。
#   near = 変換した区間の始点が今の手先に近い順(R1 の今の状態からのずれが小さい手本を先に)。lib = 従来どおりライブラリの順
ORDER = os.environ.get("TV1_ORDER", "lib")   # ★ 人手の行動を土台にして追う(既定)。0 = ゲインだけで追う旧版
SPEED = float(os.environ.get("TV1_SPEED", "1.0" if os.environ.get("TV1_FF", "1") == "1" else "1.3"))   # ★ 人手の何倍で追うか(人手は腕の最高速の 75%。1.3 倍でほぼ最高速)
# ★ 10/07 余裕を残す先生(ラストラン r2tmargin、ユーザーの指示): 隙間の狭い基タスクでは R1 の衝突が
#   掴む直前の数 mm のずれで起きる(cookie box 横: 成功の手先は障害物向きに +3.3cm、衝突は +3.9cm)。通る候補の中から
#   「掴む前の軌道を障害物へ MARGIN_SHIFTS だけずらしても通る」ものを選び、無ければ障害物から MARGIN_BIAS だけ離した軌道を試す。
#   "" = 従来(最初に通った候補)。"auto" = 掴む物にいちばん近い非対象物。"部分文字列=物の名前;…" = task_id で障害物を指定(無ければ auto)
MARGIN = os.environ.get("TV1_MARGIN", "")
MARGIN_SHIFTS = [float(x) for x in os.environ.get("TV1_MARGIN_SHIFTS", "0.008").split(",") if x.strip()]
MARGIN_BIAS = [float(x) for x in os.environ.get("TV1_MARGIN_BIAS", "0,-0.008,-0.016").split(",") if x.strip()]
MARGIN_POOL = int(os.environ.get("TV1_MARGIN_POOL", "3"))    # 余裕を測る前に集める「通る候補」の数
MARGIN_TOP = int(os.environ.get("TV1_MARGIN_TOP", "2"))      # 離し幅ごとに余裕を測る候補の数(非対象物の変位が小さい順)
MARGIN_RAD = float(os.environ.get("TV1_MARGIN_RAD", "0.25"))  # 障害物とみなす水平距離の上限(m)
MARGIN_AWAY = os.environ.get("TV1_MARGIN_AWAY", "1") == "1"   # 障害物から離れる向きのずれも測る(余裕 = 両側の段数の合計)


# ---------------------------------------------------------------- 人手の区間
def lib_for(stem):
    m, eps = load_h(stem, HP)
    goal = [tuple(g) for g in m["goal"]]
    lib = []
    for i, ep in sorted(eps.items()):
        if not bool(ep["done"]):
            continue
        segs, ach = segment(ep, goal)
        segs = [s for s in segs if s["kind"] in ("grasp", "joint", "push")]
        if segs:
            lib.append({"i": i, "segs": segs, "ach": ach, "ep": ep})
    if not lib:
        return goal, [], ()
    canon = Counter(tuple((s["kind"], s["key"]) for s in d["segs"]) for d in lib).most_common(1)[0][0]
    return goal, lib, canon


def target_of(goal, key):
    """掴む物 key の行き先(述語の第 2 引数)と述語。"""
    for g in goal:
        if len(g) == 3 and g[1] == key and g[0] in ("on", "in"):
            return g[2], g[0]
    return None, None


def a_pose(ep, name, t):
    an = [str(x) for x in ep["anames"]]
    if name not in an:
        return None
    v = ep["anch"][t, an.index(name)]
    return None if np.any(np.isnan(v)) else v


def pre_start(ep, t_contact, rad=0.10, back_max=40):
    """接触の時刻から、手先がその点から rad 以内にいる間さかのぼる(最大 back_max)。"""
    e = ep["eef"]; c = e[t_contact]; t = t_contact
    while t > 0 and t_contact - t < back_max and np.linalg.norm(e[t - 1] - c) < rad:
        t -= 1
    return t


def windows(d, seg, goal, prev_end=None):
    """区間の追い先: [(基準名, yaw だけか, t_s, t_e)]。掴みは 2 つ(物の座標で掴む / 行き先の座標で置く)。
    ★ prev_end: 直前の区間を先生が人手の同じデモで行ったとき、その終わりの時刻から続けて追う(開いた扉の横から回り込むなど、
      人手が区間の間に通った道をそのままなぞる。上がって真上から降りる移動だと扉にぶつかった)。"""
    ep = d["ep"]; T_ = len(ep["eef"])

    def start(t_contact):
        if prev_end is not None and 0 <= t_contact - prev_end <= 100:
            return int(prev_end)
        return pre_start(ep, t_contact)
    if seg["kind"] == "joint":
        ts = start(seg["t0"]); te = min(T_ - 1, seg["t1"] + 15)
        return [(seg["key"], False, ts, te, None)]
    if seg["kind"] == "push":
        ts = start(seg["t0"]); te = min(T_ - 1, seg["t1"] + 10)
        return [(seg["key"], True, ts, te, None)]
    # grasp
    names = [str(x) for x in ep["names"]]; j = names.index(seg["key"])
    tc = seg["t0"]; z0 = ep["obj"][tc, j, 2]
    tl = next((t for t in range(tc, min(T_, tc + 60)) if ep["obj"][t, j, 2] - z0 > 0.04), min(T_ - 1, tc + 25))
    ts = start(tc)
    tgt, _ = target_of(goal, seg["key"])
    tr = seg["t1"]; fin = ep["obj"][min(tr, T_ - 1), j]
    tp = tr
    while tp > tl and tr - tp < 40 and np.linalg.norm(ep["obj"][tp - 1, j, :2] - fin[:2]) < 0.12:
        tp -= 1
    te = min(T_ - 1, tr + 12)
    out = [(seg["key"], True, ts, tl, None)]
    if tgt is not None:
        out.append((tgt, True, tp, te, seg["key"]))   # 5 要素目 = 持って運ぶ物(掴み方のずれだけ人手の軌道を平行移動する)
    return out


def human_traj(d, anchor, yaw_only, ts, te, held=None):
    """人手の手先の軌道を基準の座標で。held があれば、その物の窓の頭の位置(基準の座標)も返す。"""
    ep = d["ep"]; ap = a_pose(ep, anchor, ts)
    if ap is None:
        return None
    aR = yaw_R(ap[3:]) if yaw_only else full_R(ap[3:])
    Pr, Rr = to_rel(ep["eef"][ts:te + 1], ep["quat"][ts:te + 1], ap[:3], aR)
    g = np.concatenate([ep["act"][:, 6], ep["act"][-1:, 6]])[ts:te + 1].astype(np.float32)
    obj0 = None
    if held is not None:
        names = [str(x) for x in ep["names"]]
        if held in names:
            obj0 = (ep["obj"][ts, names.index(held)] - ap[:3]) @ aR
    act = np.concatenate([ep["act"], ep["act"][-1:]])[ts:te + 1].astype(np.float64)
    return Pr, Rr, g, obj0, act, aR


# ---------------------------------------------------------------- 本体
def main() -> int:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--stems", default="all", help="all か、stem の部分文字列を | 区切り")
    ap_.add_argument("--skip-stems", default="", help="除く stem の部分文字列(| 区切り)")
    ap_.add_argument("--per-base", type=int, default=40, help="基タスクごとの R1 の失敗の上限(乱数で選ぶ)")
    ap_.add_argument("--backs", default="15,25,35")
    ap_.add_argument("--max-cand", type=int, default=8, help="区間ごとに試す人手デモの数")
    ap_.add_argument("--out", default=str(R / "work/teacher/v1"))
    ap_.add_argument("--workdir", default="/tmp/tv1_wd")
    ap_.add_argument("--shard", default="0/1")
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--keep-fail", type=int, default=0)
    # ★ 10/05 衝突だけの追加回(公式 T2 の失敗はほぼ全部「達成したのに衝突」。本番の選択は時間切れ型が半分以上)
    ap_.add_argument("--only-collided", action="store_true", help="R1 の失敗のうち衝突した本だけを選ぶ")
    ap_.add_argument("--exclude-from", default="", help="この出力先(カンマ区切り)の summary_*.json に載っている (pool, file, ep) を選ばない")
    ap_.add_argument("--dry", action="store_true", help="選ぶ本数を表示して終わる(sim を作らない)")
    # ★ 10/05 真っ黒な照明の変種を選ばない(物差し・人手再生と同じ「前の画像の画素平均 < 10 は外す」)。v1_full は照明 395 本中 377 本が真っ黒だった
    ap_.add_argument("--kin", action="store_true", help="Kintsugi 流: 衝突の手前を遅い方から試してフロンティアを決め、回復の区間の深さ 0.15/0.5/0.85 から引き継ぐ")
    # ★ 10/06 足りない分(ユーザーの指示): 引き出し・電子レンジの扉のような関節のある場面は、R1 の記録を再生すると 7〜8 割が
    #   記録からずれて候補から落ちていた(中央 9〜31mm)。引き継ぐ状態が R1 の本当の状態に十分近ければ、そこからの先生の手本は正しい組なので、許す幅を広げる
    ap_.add_argument("--allow-replay-mismatch", action="store_true", help="注釈で再生が一致しなかった R1 の失敗も候補に入れる(自前の再生で --replay-tol を確かめる)")
    ap_.add_argument("--replay-tol", type=float, default=0.002, help="R1 の記録の再生で許す手先のずれ(m)")
    ap_.add_argument("--include-from", default="", help="この出力先(カンマ区切り)の summary_*.json に載っている (pool, file, ep) だけを選ぶ")
    ap_.add_argument("--r1-done", action="store_true", help="R1 が達成まで進んだ失敗(達成+衝突)だけを選ぶ")
    ap_.add_argument("--kin-known", default="", help="Kintsugi 流で、この出力先の summary の (失敗, t0) の成否を再利用(回し直さず、同じ t0 の手本も作らない)")
    ap_.add_argument("--kin-scan", default="10,25,50,mid,dev", help="フロンティアを探す点(遅い方から。数字 = 衝突の何 step 前、mid = 区間の始まりとの中間、dev = 区間の始まり)")
    ap_.add_argument("--min-bright", type=float, default=10.0, help="照明カテゴリで R1 の最初の前の画像の画素平均がこれ未満の回は選ばない(0 で無効)")
    # ★ 10/30 R3 の穴埋め(records/2026-10-30/r3x.md): 平均化 OFT の採点条件の失敗(r3gen/dgte_i0)から引き継ぎ、最初からの通しの成功手本を作る
    ap_.add_argument("--pool-dirs", default="", help="失敗の記録を読む置き場(カンマ区切りの絶対パス)。省略時は Mac の R1 の 3 プール。objpos の注釈が無い置き場は --allow-replay-mismatch と併用")
    ap_.add_argument("--tasks-file", default="", help="この一覧(1 行 1 task_id)の課題だけを選ぶ")
    ap_.add_argument("--no-ruler-skip", action="store_true", help="物差しの課題も選ぶ(R3 は課題を学習から抜かない方針)")
    ap_.add_argument("--prefix-img", action="store_true", help="引き継ぐ前(R1/OFT の記録の再生)の画像も撮って保存する(通しの手本を作るため)")
    a = ap_.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    backs = [int(x) for x in a.backs.split(",")]
    ruler = set()
    for rf in ([] if a.no_ruler_skip else RULERS):
        p = R / "work/evalcfg" / rf
        if p.exists():
            ruler |= {ln.split(",")[0].strip() for ln in p.read_text().splitlines() if ln.strip()}
    want = STEMS if a.stems == "all" else [s for s in STEMS if any(k in s for k in a.stems.split("|"))]
    if a.skip_stems:
        want = [s for s in want if not any(k in s for k in a.skip_stems.split("|"))]
    want = [s for s in want if s not in UNSOLV and (HP / f"{s}.npz").exists()]
    si, sn = (int(x) for x in a.shard.split("/"))

    # ---- R1 の失敗を集める(再生が一致した ok だけ、物差しの task_id は除く)
    excl = set()
    for dx in [x for x in a.exclude_from.split(",") if x.strip()]:
        sums = sorted(Path(dx).glob("summary_*.json"))
        if not sums:
            raise SystemExit(f"--exclude-from {dx} に summary_*.json が無い(本番が終わっていない?)")
        for sp_ in sums:
            excl |= {(r["pool"], r["file"], int(r["ep"])) for r in json.loads(sp_.read_text())}
    if excl:
        print(f"除外: 既に試した {len(excl)} 本", flush=True)
    incl = set()
    for dx in [x for x in a.include_from.split(",") if x.strip()]:
        for sp_ in sorted(Path(dx).glob("summary_*.json")):
            incl |= {(r["pool"], r["file"], int(r["ep"])) for r in json.loads(sp_.read_text())}
    if a.include_from:
        print(f"対象: {a.include_from} で試した {len(incl)} 本だけ", flush=True)
    known_t0 = defaultdict(dict)
    for dx in [x for x in a.kin_known.split(",") if x.strip()]:
        for sp_ in sorted(Path(dx).glob("summary_*.json")):
            for r in json.loads(sp_.read_text()):
                kk_ = (r["pool"], r["file"], int(r["ep"]))
                known_t0[kk_][int(r["t0"])] = bool(known_t0[kk_].get(int(r["t0"]), False) or r["teacher_ok"])
    if a.kin_known:
        print(f"既知の引き継ぎ: {sum(len(v) for v in known_t0.values())} 点({len(known_t0)} 本)", flush=True)
    by_stem = defaultdict(list); n_dark = 0
    only = {l.strip() for l in open(a.tasks_file) if l.strip()} if a.tasks_file else None
    pdirs = [Path(x) for x in a.pool_dirs.split(",") if x.strip()] if a.pool_dirs else [R / "work" / p for p in POOLS]
    for pdir in pdirs:
        for f in sorted(pdir.glob("*.npz")):
            if f.name.endswith(".objpos.npz"):
                continue
            side = pdir.parent / f"{pdir.name}_objpos" / f"{f.stem}.objpos.npz"
            if not side.exists() and not a.allow_replay_mismatch:
                continue
            try:
                m = json.loads(str(np.load(f, allow_pickle=True)["meta"].item()))
                ms = json.loads(str(np.load(side, allow_pickle=True)["meta"].item())) if side.exists() else {"episodes": [{} for _ in m["episodes"]]}
            except Exception:
                continue
            if only is not None and m["task_id"] not in only:
                continue
            s = stem_for(m["task_id"])
            if s not in want or m["task_id"] in ruler:
                continue
            zimg = None
            for i, e in enumerate(m["episodes"]):
                if e.get("success") or (not ms["episodes"][i].get("ok") and not a.allow_replay_mismatch):
                    continue
                if a.only_collided and not e.get("collided"):
                    continue
                if (pdir.name, f.name, i) in excl:
                    continue
                if a.include_from and (pdir.name, f.name, i) not in incl:
                    continue
                if a.r1_done and int(e.get("steps", MAXS)) >= MAXS:
                    continue
                if a.min_bright > 0 and m.get("category") == "Light Conditions":
                    try:
                        if zimg is None:
                            zimg = np.load(f, allow_pickle=True)
                        fr0 = jpeg_list(zimg[f"front_{i}"])[0]
                        if float(np.asarray(Image.open(io.BytesIO(fr0)).convert("RGB"), np.float32).mean()) < a.min_bright:
                            n_dark += 1; continue
                    except Exception:
                        pass
                by_stem[s].append((f, i, m))
    if n_dark:
        print(f"真っ黒な照明の回を除いた: {n_dark} 本(明るさ < {a.min_bright:g})", flush=True)
    rng = random.Random(a.seed)
    picks = []
    for s in want:
        L = by_stem.get(s, []); rng.shuffle(L)
        picks += [(s, f, i, m) for f, i, m in L[: a.per_base]]
    picks = [p for k, p in enumerate(picks) if k % sn == si]
    print(f"基タスク {len(want)}・R1 の失敗 {sum(len(v) for v in by_stem.values())} → この shard {len(picks)} 本 × back {backs}", flush=True)
    if a.dry:
        nd = sum(1 for _, f, i, m in picks if m["episodes"][i]["steps"] < 300 and m["episodes"][i].get("collided"))
        print(f"(dry) 達成+衝突 {nd}・基タスク {len({s_ for s_, _, _, _ in picks})}", flush=True)
        return 0
    E = Envs([m["task_id"] for _, _, _, m in picks], f"{a.workdir}_{si}")
    libs = {}
    results = []; t_start = time.time()
    for k, (stem, f, ep_i, m) in enumerate(picks, 1):
        if stem not in libs:
            libs[stem] = lib_for(stem)
        goal, lib, canon = libs[stem]
        tid = m["task_id"]
        if tid not in E.infos or not lib:
            print(f"[{k}] {stem[:44]} 飛ばす(info={tid in E.infos} 人手の区間={len(lib)})", flush=True); continue
        info, env, interest = E.make(tid)
        d = np.load(f, allow_pickle=True)
        acts = np.asarray(d[f"action_{ep_i}"], np.float32); st = np.asarray(d[f"state_{ep_i}"], np.float32)
        N = len(m["episodes"]); seed0 = int(m.get("seed0", 42)); off0 = int(m.get("init_off") or 0)
        init = E.em.get_perturbed_init_states(info, E.PC(), N + off0)[off0:]
        seed = seed0 + ep_i

        def reset_to(t_stop):
            random.seed(seed); np.random.seed(seed % (2 ** 32))
            env.reset(); env.sim.set_state_from_flattened(init[ep_i % len(init)]); env.sim.forward()
            dim = env.robots[0].action_dim
            o = None
            for _ in range(10):
                o, _, _, _ = env.step(np.zeros(dim))
            return o, dim
        # ---- R1 の記録を最後まで再生して、衝突・述語の進みを調べる
        obs, dim = reset_to(0)
        p0 = nonint_p0(obs, interest)
        gs = goal_states(env)
        err = 0.0; tc = None; prog = []; last_np = sum(pred_status(env, gs))
        for t in range(len(acts)):
            err = max(err, float(np.abs(np.asarray(obs["robot0_eef_pos"]) - st[t][:3]).max()))
            obs, _, _, _ = env.step(acts[t])
            if tc is None and any(float(np.sum(np.abs(np.asarray(obs.get(kk + "_pos", v)) - v))) > 0.001 for kk, v in p0.items()):
                tc = t
            npr = sum(pred_status(env, gs))
            if npr > last_np:
                prog.append(t)
            last_np = npr
        if err > a.replay_tol:
            print(f"[{k}] {stem[:44]} 飛ばす: 再生の誤差 {err*1000:.1f}mm", flush=True); env.close(); continue
        if tc is not None and tc <= 5:
            # ★ 静定の直後に物が動く = 場面のせい(LIVING_ROOM の物の落下など)。採点でも衝突になるので手本にならない
            print(f"[{k}] {stem[:44]} 飛ばす: {tc} step で非対象物が動く(場面のせい)", flush=True); env.close(); continue
        if tc is not None:
            # ★ 10/05 衝突した本は、衝突より前の進みだけを「済み」とする(衝突の後の進みは採点で無効)。
            #   以前は R1 が達成まで進んだ本(達成+衝突 = 公式 T2 の失敗のほぼ全部)で引き継ぎ点が本の終わりになり、
            #   ログも出さずに飛ばしていた(本番 v1_full で約 300 本中 8 本しか試せていなかった)
            prog = [t for t in prog if t < tc]
        g = acts[:, 6] > 0
        t_prog = prog[-1] if prog else 0
        closes = [t for t in range(max(t_prog, 1), len(g)) if g[t] and not g[t - 1]]
        event = tc if tc is not None else (closes[0] if closes else min(len(acts) - 1, t_prog + 40))
        r1 = "衝突" if m["episodes"][ep_i].get("collided") else "時間切れ"
        # ★ 時間の予算: R1 が済ませた区間の数(述語の進み)から残りの区間を決め、人手がそれに要した step の中央値で t0 の上限を決める
        n_done = len(prog)
        need = need_steps(lib, canon, n_done, goal)
        t_lo = t_prog + 1 if prog else 0
        need_raw = need
        need = int(need / (1.35 if FF else SPEED))
        t_hi = MAXS - need - 15
        if t_hi < t_lo and prog:
            # ★ R1 が済ませた後では間に合わない → 最初の区間から先生がやり直す(t0 は最初の進みより前)
            need_raw = need_steps(lib, canon, 0, goal); need = int(need_raw / (1.35 if FF else SPEED)); t_lo = 0; t_hi = min(MAXS - need - 15, prog[0])
            event = min(event, t_hi + backs[0])
        if t_hi < t_lo:
            print(f"[{k}] {stem[:44]} 飛ばす: 時間が足りない(済 {n_done} 区間・残りに人手で {need} step・最後の進み {t_prog})", flush=True)
            env.close(); continue
        tried_t0 = set()
        t_dev_ = max(t_lo, 0)

        def attempt(t0, back, role=""):
            if t0 in tried_t0:
                return None
            if t0 >= len(acts) - 1:
                print(f"[{k}] back {back}: t0={t0} が R1 の本の終わり({len(acts)} step)→ 飛ばす", flush=True); return None
            tried_t0.add(t0)
            obs, dim = reset_to(0)
            pre = Rec() if a.prefix_img else None
            for t in range(t0):
                if pre is not None:
                    pre.push(obs, acts[t], "prefix")
                obs, _, _, _ = env.step(acts[t])
            if any(float(np.sum(np.abs(np.asarray(obs.get(kk + "_pos", v)) - v))) > 0.001 for kk, v in p0.items()):
                print(f"[{k}] back {back}: t0={t0} までに接触 → 飛ばす", flush=True); return None
            # ★ 時間が足りないときだけ速めて追う: 残りに人手で need_raw step、使えるのは MAXS − t0 − 20
            # 先生は区間の間の移動が加わり、人手の約 1.4 倍の step を使う(10/05 試走の実測)
            sp = float(np.clip(1.4 * need_raw / max(MAXS - t0 - 20, 1), 1.0, 1.35)) if FF else SPEED
            res = run_teacher(env, obs, dim, p0, gs, goal, lib, canon, acts, t0, a.max_cand, tid, sp)
            ok, rec, why, phases = res
            if ok and (rec is None or len(rec.acts) < 12):
                # ★ 10/06 再生のずれを許すと、引き継いだ時点で既に達成している回がある(先生の行動 0 で「成功」→ 保存で落ちた)。手本にならないので失敗扱い
                ok = False; why = f"先生の行動が {0 if rec is None else len(rec.acts)} step(引き継ぎ時点で既に達成)"
            r = {"task_id": tid, "file": f.name, "pool": f.parent.name, "ep": ep_i, "family": family(tid), "category": m["category"], "speed": round(sp, 3),
                 "r1": r1, "r1_done": bool(m["episodes"][ep_i]["steps"] < MAXS), "event": event, "t_collide": tc, "t_prog": t_prog, "back": back, "t0": t0, "teacher_ok": ok, "why": why,
                 "phases": phases, "margin": (getattr(rec, "margin", []) if rec is not None else []), "stem": stem, "teacher": "v1", "kin_role": role, "t_dev": t_dev_, "replay_err_mm": round(err * 1000, 2)}
            results.append(r)
            if ok:
                payload = {"meta": json.dumps(r, ensure_ascii=False), "prefix_action": acts[:t0], "prefix_state": st[:t0],
                           "teacher_action": np.stack(rec.acts).astype(np.float32), "teacher_state": np.stack(rec.states).astype(np.float32),
                           "teacher_seg": np.array(rec.seg),
                           "teacher_front": np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.front), np.uint8),
                           "teacher_wrist": np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in rec.wrist), np.uint8)}
                if pre is not None:   # ★ 10/30 通しの手本用: 引き継ぐ前の再生の画像と状態(sim で撮り直したもの)
                    payload.update(prefix_front=np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in pre.front), np.uint8),
                                   prefix_wrist=np.frombuffer(b"".join(len(x).to_bytes(4, "little") + x for x in pre.wrist), np.uint8),
                                   prefix_state_sim=(np.stack(pre.states).astype(np.float32) if pre.states else np.zeros((0, 1), np.float32)))
                np.savez_compressed(out / f"{f.parent.name}__{f.stem}_ep{ep_i}_b{back}.npz", **payload)   # ★ 10/05 プール名を入れる(_rb と同名のファイルで 25 本上書きしていた)
            el = time.time() - t_start
            print(f"[{k}/{len(picks)}] {stem[:44]:44s} {m['category'][:6]} R1 {r1} 事象 {event} back {back} t0={t0} → "
                  f"{'成功' if ok else '失敗'} {len(rec.acts) if rec else 0}step | {why} | {phases} | {el/len(results):.0f}秒/回", flush=True)
            if os.environ.get("TV1_DUMP") and rec is not None and len(rec.front):
                dd = Path(os.environ["TV1_DUMP"]); dd.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dd / f"{k}_b{back}_{'ok' if ok else 'ng'}.npz", front=np.array(rec.front, dtype=object),
                                    wrist=np.array(rec.wrist, dtype=object), seg=np.array(rec.seg), state=np.stack(rec.states))
            if os.environ.get("TV1_DEBUG"):
                from itertools import groupby
                print("     step の内訳:", [(lb, len(list(gg))) for lb, gg in groupby(rec.seg)], flush=True)
            return bool(ok)

        prior = known_t0.get((f.parent.name, f.name, ep_i), {})
        tried_t0 |= set(prior)   # 既知の点は回し直さない(同じ手本を二重に作らない)
        if a.kin and tc is not None:
            # ★ 10/05 夜 Kintsugi 流(ユーザーの指示、Snegirev 2026 arXiv:2609.31048):
            #   衝突の手前を遅い方から(back = KIN_SCAN)試し、最初に先生が成功した点をフロンティア t_f とみなす(先生はほぼ決定的なので「1 回でも達成」で回復可能)。
            #   回復の区間 [t_dev, t_f](t_dev = 失敗の区間の始まり = 衝突前の最後の進み)の深さ 0.15 / 0.5 / 0.85 からも引き継ぐ
            # ★ 探し方(10/05 夜 試走で直した): 衝突の数十 step 前まで全部失敗する回は、ほとんどが時間切れ(遅く引き継ぐと残りの区間をこなす時間が無い)。
            #   数字の back を遅い方から → mid = 区間の始まりと最後に試した点の中間 → dev = 区間の始まり(t_dev)。最大 5 回、成功した最初の点を t_f に
            t_f = None; last_t0 = tc
            for kb in a.kin_scan.split(","):
                kb = kb.strip()
                if kb == "mid":
                    t0 = (t_dev_ + last_t0) // 2
                elif kb == "dev":
                    t0 = t_dev_
                else:
                    t0 = tc - int(kb)
                t0 = int(min(t0, t_hi))
                if t0 < t_dev_:
                    continue
                if kb in ("mid", "dev") and abs(t0 - last_t0) < 8:
                    continue   # 直前に試した点とほぼ同じ状態(区間が短い)= 試し直しになるので飛ばす
                last_t0 = t0
                if t0 in prior:   # ★ 既知(① で試した点)の成否をそのまま使う
                    if prior[t0]:
                        t_f = t0; break
                    continue
                if attempt(t0, kb, "scan"):
                    t_f = t0; break
            if t_f is None:
                print(f"[{k}] 金継ぎ: 回復できる点が無い(区間 {t_dev_}〜{tc})", flush=True)
            else:
                for dpt in (0.15, 0.5, 0.85):
                    attempt(int(round(t_dev_ + dpt * (t_f - t_dev_))), f"d{dpt}", f"d{dpt}")
        else:
            for back in backs:
                attempt(int(min(max(t_lo, event - back, 0), t_hi)), back)
        env.close()
    (out / f"summary_{si}.json").write_text(json.dumps(results, ensure_ascii=False, indent=1))
    n_ok = sum(r["teacher_ok"] for r in results)
    print(f"=== 先生 v1: {n_ok}/{len(results)} 成功、{(time.time()-t_start)/max(1,len(results)):.0f} 秒/回 ===", flush=True)
    return 0


def need_steps(lib, canon, n_done, goal):
    """残りの区間(canon[n_done:])を人手がこなした step 数の中央値(前の区間の終わり〜デモの終わり)。"""
    rem = canon[n_done:]
    if not rem:
        return 30
    v = []
    for d in lib:
        segs = d["segs"]; T_ = len(d["ep"]["eef"])
        first = next((s for s in segs if (s["kind"], s["key"]) == rem[0]), None)
        if first is None:
            continue
        idx = segs.index(first)
        t_from = windows(d, segs[idx - 1], goal)[-1][3] if idx > 0 else pre_start(d["ep"], first["t0"])
        v.append(T_ - t_from)
    return int(np.median(v)) if v else 150


def phase_done(env, kind, key, goal, joint0, d_ref):
    """いまの場面でその区間が済んでいるか。"""
    gs = [tuple(g) for g in goal]
    if kind == "grasp":
        tgt, pred = target_of(goal, key)
        if tgt is None:
            return False
        return bool(pred_status(env, [(pred, key, tgt)])[0])
    if kind == "push":
        for g in gs:
            if len(g) == 3 and g[1] == key:
                return bool(pred_status(env, [g])[0])
        return False
    # joint: 目標の述語(その固定物の open/close/turnon)が真か、人手の終わりの値に十分近いか
    rel = [g for g in gs if len(g) == 2 and g[1].startswith(key)]
    if rel:
        return all(pred_status(env, rel))
    js = joint_states(env).get(key)
    if js is None or d_ref is None:
        return False
    v0, v1 = d_ref
    return float(np.max(np.abs(js - v1))) < 0.3 * max(float(np.max(np.abs(v1 - v0))), 1e-3)


def joint_ref(d, key):
    """人手デモでの関節 key の始めと終わりの値。"""
    ep = d["ep"]; jn = [str(x) for x in ep["jnames"]]; jd = [int(x) for x in ep["jdims"]]
    if key not in jn:
        return None
    off = sum(jd[:jn.index(key)]); n = jd[jn.index(key)]
    return ep["joints"][0, off:off + n], ep["joints"][-1, off:off + n]


def margin_dir(obs, kind, key, tid, p0):
    """掴む物 key から見た障害物の水平の向き。障害物 = MARGIN の指定(tid の部分文字列)か、いちばん近い非対象物(MARGIN_RAD 以内)。"""
    if kind != "grasp" or f"{key}_pos" not in obs:
        return None
    pk = np.asarray(obs[f"{key}_pos"], np.float64)
    names = [n for n in p0 if f"{n}_pos" in obs]

    def dxy(n):
        return float(np.linalg.norm(np.asarray(obs[f"{n}_pos"], np.float64)[:2] - pk[:2]))
    want = None
    for spec in MARGIN.split(";"):
        if "=" in spec:
            sub, nm = (x.strip() for x in spec.split("=", 1))
            if sub and sub in tid and nm in names:
                want = nm
    if want is None or dxy(want) > MARGIN_RAD:
        near = sorted((dxy(n), n) for n in names)
        want = near[0][1] if near and near[0][0] <= MARGIN_RAD else None
    if want is None:
        return None
    v = np.asarray(obs[f"{want}_pos"], np.float64)[:2] - pk[:2]
    if float(np.linalg.norm(v)) < 1e-6:
        return None
    u = np.zeros(3); u[:2] = v / np.linalg.norm(v)
    return want, u


def run_teacher(env, obs, dim, p0, gs, goal, lib, canon, acts, t0, max_cand, tid, speed=1.0):
    """t0 の場面から、済んでいない区間を順に。戻り値 (成功, rec, 理由, 区間の記録)。"""
    rec = Rec(record=True)
    rec.margin = []
    if t0 > 0:
        rec.prev_tr = np.asarray(acts[t0 - 1][:3], np.float32).copy()
    dmax = {}

    def watch(o):
        for kk, v in p0.items():
            c = o.get(kk + "_pos")
            if c is not None:
                dd = float(np.sum(np.abs(np.asarray(c) - v)))
                if dd > dmax.get(kk, 0.0):
                    dmax[kk] = dd

    def collided():
        return any(v > 0.001 for v in dmax.values())
    phases = []
    prev_seg_by_demo = None   # 直前の区間を先生が行ったときの (kind, key)。人手の同じデモの終わりから続ける
    # 0) 閉じていたら開いて少し上がる(R1 が閉じかけ・何かを持ったまま止まった所から引き継ぐことがある)
    gq = np.asarray(obs["robot0_gripper_qpos"]); width = float(gq[0] - gq[1])
    if width < 0.06 or (t0 > 0 and acts[t0 - 1][6] > 0):
        for _ in range(6):
            a = np.zeros(dim, np.float32); a[6] = -1.0; a[2] = 0.15
            rec.push(obs, a, "open"); obs, _, _, _ = env.step(a); watch(obs)
    for (kind, key) in canon:
        refs = [d for d in lib if any(s["kind"] == kind and s["key"] == key for s in d["segs"])]
        jr = joint_ref(refs[0], key) if (kind == "joint" and refs) else None
        if phase_done(env, kind, key, goal, None, jr):
            phases.append(f"{kind}:{key}=済"); prev_seg_by_demo = None; continue
        snap = Snap(env, obs)
        n_rec = len(rec.acts); prev_tr = None if rec.prev_tr is None else rec.prev_tr.copy(); dsave = dict(dmax)
        ok_phase = False; why = "候補なし"
        cand = refs
        if ORDER == "near" and len(refs) > 1:
            eef0 = np.asarray(obs["robot0_eef_pos"], np.float64)

            def _start_dist(d_):
                try:
                    sg = next(s_ for s_ in d_["segs"] if s_["kind"] == kind and s_["key"] == key)
                    pe = None
                    if prev_seg_by_demo is not None:
                        ps_ = next((s_ for s_ in d_["segs"] if (s_["kind"], s_["key"]) == prev_seg_by_demo and s_["t1"] <= sg["t0"]), None)
                        if ps_ is not None:
                            pe = windows(d_, ps_, goal)[-1][3]
                    anc_, yo_, ts_, te_, held_ = windows(d_, sg, goal, pe)[0]
                    ht_ = human_traj(d_, anc_, yo_, ts_, te_, held_)
                    ca_ = anchor_pose(env, anc_)
                    if ht_ is None or ca_ is None:
                        return float("inf")
                    aR_ = yaw_R(ca_[3:]) if yo_ else full_R(ca_[3:])
                    Pw_, _ = to_world(ht_[0], ht_[1], ca_[:3], aR_)
                    return float(np.linalg.norm(np.asarray(Pw_[0], np.float64) - eef0))
                except Exception:
                    return float("inf")
            cand = sorted(refs, key=_start_dist)
        def run_cand(d, shift=None):
            """候補 d を区間の頭から(写しを戻して)行う。shift = 掴む前の窓(持っていない間)の軌道に足す平行移動(世界座標 m)。"""
            nonlocal obs
            obs = snap.restore(); del rec.acts[n_rec:], rec.front[n_rec:], rec.wrist[n_rec:], rec.states[n_rec:], rec.seg[n_rec:]
            rec.prev_tr = None if prev_tr is None else prev_tr.copy(); dmax.clear(); dmax.update(dsave)
            seg = next(s for s in d["segs"] if s["kind"] == kind and s["key"] == key)
            prev_end = None
            if prev_seg_by_demo is not None:
                ps = next((s for s in d["segs"] if (s["kind"], s["key"]) == prev_seg_by_demo and s["t1"] <= seg["t0"]), None)
                if ps is not None:
                    prev_end = windows(d, ps, goal)[-1][3]
            holding = False
            for (anc, yaw_only, ts, te, held) in windows(d, seg, goal, prev_end):
                ht = human_traj(d, anc, yaw_only, ts, te, held)
                cur_a = anchor_pose(env, anc)
                if ht is None or cur_a is None:
                    return False, f"基準 {anc} が無い"
                Pr, Rr, gcmd, obj0, hact, aR_h = ht
                aR = yaw_R(cur_a[3:]) if yaw_only else full_R(cur_a[3:])
                Pw, Rw = to_world(Pr, Rr, cur_a[:3], aR)
                if obj0 is not None and f"{held}_pos" in obs:
                    # ★ 持っている物が人手と同じ道を通るよう、掴み方のずれ(手先 − 物)の差だけ軌道を平行移動する
                    h_off = Pw[0] - (obj0 @ aR.T + cur_a[:3])
                    o_off = np.asarray(obs["robot0_eef_pos"], np.float64) - np.asarray(obs[f"{held}_pos"], np.float64)
                    Pw = Pw + (o_off - h_off)
                if shift is not None and held is None:
                    Pw = Pw + shift
                clear = max(float(Pw[0][2]), float(np.asarray(obs["robot0_eef_pos"])[2])) + 0.06
                if FF:
                    okt, obs, n1, _ = transit_smooth(env, obs, rec, Pw[0], Rw[0], watch, dim, clear, 1.0 if holding else -1.0)
                else:
                    okt, obs, n1, _ = transit(env, obs, rec, Pw[0], Rw[0], watch, dim, clear, 1.0 if holding else -1.0)
                if collided():
                    return False, f"{kind} 移動で接触"
                if FF:
                    okk, obs, n2, done = track_ff(env, obs, rec, Pw, Rw, gcmd, hact, aR @ aR_h.T, watch, dim, label=f"{kind}:{key}", speed=speed)
                else:
                    okk, obs, n2, done = track(env, obs, rec, Pw, Rw, gcmd, watch, dim, label=f"{kind}:{key}", speed=SPEED)
                if collided():
                    return False, f"{kind} で接触"
                if t0 + len(rec.acts) > MAXS:
                    return False, "時間切れ"
                holding = bool(gcmd[-1] > 0)
            if phase_done(env, kind, key, goal, None, jr):
                return True, ""
            return False, f"{kind}:{key} 未達"

        od = margin_dir(obs, kind, key, tid, p0) if MARGIN else None
        if od is None:
            for d in cand[:max_cand]:
                okc, why_c = run_cand(d)
                if okc:
                    ok_phase = True; break
                why = why_c
        else:
            # ★ 余裕で選ぶ(候補 × 離し幅 b を必要な分だけ試す): (候補, b) の余裕 T = 掴む前の軌道を b からさらに障害物へ
            #   MARGIN_SHIFTS ずらしても通る段数。b = 0 で通る候補(MARGIN_POOL 個まで)から測り、T が満点でなければ障害物から離した b を試す
            #   (b < 0 は 0 で通らなかった候補も試す = 近すぎて当たる場面を救う)。T 満点の最小 |b| を採り、無ければ T の大きい順。最後にもう一度行って記録する
            oname, u = od
            n_c = min(max_cand, len(cand)); memo = {}

            def P(ci, b):
                kk = (ci, round(float(b), 4))
                if kk not in memo:
                    okc, why_c = run_cand(cand[ci], b * u if abs(b) > 1e-9 else None)
                    memo[kk] = (okc, max(dmax.values(), default=0.0), why_c)
                return memo[kk][0]
            pass0 = []
            for ci in range(n_c):
                if P(ci, 0.0):
                    pass0.append(ci)
                    if len(pass0) >= MARGIN_POOL:
                        break
            scored = []
            for b in sorted(MARGIN_BIAS, key=abs):
                if abs(b) < 1e-9:
                    cb = pass0
                else:
                    cb = []
                    for ci in pass0 + [c for c in range(n_c) if c not in pass0]:
                        if len(cb) >= MARGIN_TOP:
                            break
                        if P(ci, b):
                            cb.append(ci)
                for ci in sorted(cb, key=lambda c: memo[(c, round(float(b), 4))][1])[:MARGIN_TOP]:
                    n_ok = 0
                    for s_ in MARGIN_SHIFTS:
                        if not P(ci, b + s_):
                            break
                        n_ok += 1
                    # ★ 反対向き(障害物から離れる側)にも同じだけずらして通るか。plate と ramekin の間の椀は、R1 では障害物から離れた側(皿の側)の縁を
                    #   押して椀ごと ramekin へ押し出す衝突が多い(s < −1cm で衝突 50〜100%)→ 片側だけの余裕では足りない
                    n_aw = 0
                    if MARGIN_AWAY:
                        for s_ in MARGIN_SHIFTS:
                            if not P(ci, b - s_):
                                break
                            n_aw += 1
                    scored.append((n_ok + n_aw, n_ok, -abs(b), -memo[(ci, round(float(b), 4))][1], -ci, ci, b, n_aw))
                if any(x[0] == len(MARGIN_SHIFTS) * (2 if MARGIN_AWAY else 1) for x in scored):
                    break
            if not scored:
                why = next((v[2] for v in reversed(list(memo.values())) if v[2]), why)
            else:
                _, n_ok, nb, ndm, _, ci, b, n_aw = max(scored, key=lambda x: x[:5])
                okc, why_c = run_cand(cand[ci], b * u if abs(b) > 1e-9 else None)
                if okc:
                    ok_phase = True
                    rec.margin.append({"phase": f"{kind}:{key}", "obst": oname, "T": n_ok, "T_away": n_aw, "T_max": len(MARGIN_SHIFTS),
                                       "bias_mm": round(b * 1000, 1), "cand": ci, "n_pass0": len(pass0), "runs": len(memo) + 1,
                                       "dmax_mm": round(-ndm * 1000, 3)})
                else:
                    why = f"余裕つきの再実行が通らない({why_c})"
        phases.append(f"{kind}:{key}={'ok' if ok_phase else 'x'}")
        if not ok_phase:
            return False, rec, why, phases
        prev_seg_by_demo = (kind, key)
    # 最後に少し上がって達成を待つ(env の done)
    done = all(pred_status(env, gs))
    for _ in range(6):
        if done:
            break
        a = np.zeros(dim, np.float32); a[2] = 0.2; a[6] = -1.0
        a = rate_limit(a, rec.acts[-1] if rec.acts else None, RATE_TR0, RATE_RO0)   # ★ 10/05 最後の区間からの飛びを消す
        rec.push(obs, a, "settle"); obs, _, done, _ = env.step(a); watch(obs)
        done = done or all(pred_status(env, gs))
    if collided():
        return False, rec, "最後に接触", phases
    if not done:
        return False, rec, "全体が未達", phases
    if t0 + len(rec.acts) > MAXS:
        return False, rec, "時間切れ", phases
    return True, rec, "", phases


if __name__ == "__main__":
    sys.exit(main())
