#!/usr/bin/env python3
"""自作の逆転タスクを **方策サーバー** で評価する。

公式パイプラインは我々の生成タスクを登録できない（`.pruned_init` が要る）ので、
BDDL から直接 env を作って /act を叩く。成功判定と衝突判定は公式と同じ定義:

    contact guard を入れる（compe.t3.register._install_table_contact_guard）
    success = env の done AND 衝突なし
    衝突 = obj_of_interest 以外の物体の L1 変位 > 1mm

## 何を切り分けるか
公式4タスクで 0.000 だったとき、原因は2つに割れる:
    ① 学習が成立していない  → **学習に使ったタスクでも解けない**
    ② 未知タスクへの汎化    → 学習タスクは解けるが holdout で落ちる
"""
from __future__ import annotations
import argparse, json, os, re, sys, time
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parent.parent
CAM = int(os.environ.get("LIBERO_EVAL_CAMERA", "128"))
ACT_SCALE = float(os.environ.get("PARC_ACT_SCALE", "1.0"))   # 推論時の並進倍率(既定 1 = 無変更)
# ★ 10/18 公式 rollout.py:192-198 は方策の前後で env_manager.apply_observation_noise / apply_action_noise を掛ける
#   (pipeline/environment.py:151-181、Track 別の値は配布版で空)。観測ノイズは画像に σ×255、画像以外(proprio 含む)に
#   σ をそのまま足す = グリッパ開度(正規化幅 0.038)が最も弱い。式は公式と同じ、乱数は env と別の専用 rng。既定 0 = 無変更
OBS_NOISE = float(os.environ.get("PARC_T3_OBS_NOISE", "0"))
ACT_NOISE = float(os.environ.get("PARC_T3_ACT_NOISE", "0"))
_NRNG = np.random.default_rng(int(os.environ.get("PARC_T3_NOISE_SEED", "0")))
STOP_AFTER = int(os.environ.get("PARC_T3_STOP_AFTER", "0"))   # 先頭 N 課題で止める(条件の乱数は課題順に共有なので先頭 N は全件の実行と同じ条件)


NOISE_ONLY = os.environ.get("PARC_T3_NOISE_ONLY", "")   # 切り分け用: "" = 公式どおり全部 / "image" = 画像だけ / "nonimage" = 画像以外だけ


ORACLE_GOAL = os.environ.get("PARC_ORACLE_GOAL", "0") == "1"
GT_DUMP = os.environ.get("PARC_T3_GT_DUMP", "")
TRACE = open(os.environ["PARC_T3_TRACE"], "a") if os.environ.get("PARC_T3_TRACE") else None
TRAJ_DIR = os.environ.get("PARC_T3_TRAJ", "")
REPLAY = os.environ.get("PARC_T3_REPLAY", "")   # ★ 11/22 測定専用: 記録済みの軌跡(PARC_T3_TRAJ の置き場)の行動列を方策の代わりに流し直し、関心物でない物の動き(衝突の判定の量)と接触を step ごとに PARC_T3_REPLAY_OUT(jsonl)へ残す。サーバは要らない。条件の乱数を揃えるため、元の通しと同じ引数で呼ぶ


class _Replay:
    def __init__(s, d): s.d = Path(d); s.A = None; s.i = 0
    def set(s, stem, ep):
        p = s.d / f"{stem[:120]}_ep{ep}.npz"; s.A = np.load(p, allow_pickle=True)["traj"] if p.exists() else None; s.i = 0
    def reset(s, **k): s.i = 0
    def get_action(s, o):
        a = s.A[min(s.i, len(s.A) - 1), 14:21] if s.A is not None else np.r_[np.zeros(6), -1.0]; s.i += 1; return np.asarray(a, np.float64)
GDUMP = os.environ.get("PARC_T3_GDUMP", "")   # ★ 11/20 測定専用: step ごとの本当の状態(目標の組ごとの 物−置き先の水平・高さ、手−物、指)。「終わり」の枝の正解づけ用(work/t3lite/xl_join.py)
REQDUMP = os.environ.get("PARC_T3_REQDUMP", "")   # ★ 11/21 収集専用: 2 つ以上運ぶ課題で「物を離した後」の画面(方策に送るのと同じ絵)に、まだ領域に入っていない最初の目標の物の今の位置と置き場(本当の値・画素は丸めない)を付ける。形式は mini4.py の REQSAVE(gt_req)と同じ欄 + cm・cond・state。聞き直しの読み手 qwen_req を、通しの全部重ねと同じ作りの絵で教え直すため(work/t3lite/req_col.sh)。シムは読むだけ
FXGT = os.environ.get("PARC_T3_FXGT", "") or (str(R / "work/t3lite/fxh/fxgt") if (R / "work/t3lite/fxh/FXGT_ON").exists() else "")   # ★ 11/21 測定専用: 什器だけの課題(F_)の本当の点(型・A・B・手首)とカメラ行列を <置き場>/<--out の名前>.jsonl に残す(work/t3lite/fx_pts.py)。走っている列に環境変数を足せないので旗のファイルでも入る


def _req_sat(env, gm, pp):
    """REQDUMP 用: 目標の組ごとに、採点と同じ述語(_eval_predicate)で「もう満たしたか」。述語が引けない組は 物−置き先の水平 5cm 以内(mini4.py の REQR)。"""
    _e = env.env if hasattr(env, "env") else env; gs = getattr(_e, "parsed_problem", {}).get("goal_state", []); out = []
    for k, (on, rn) in enumerate(gm):
        g = next((x for x in gs if len(x) == 3 and x[1] == on and x[2] == rn), None); ok = None
        if g is not None:
            try: ok = bool(_e._eval_predicate(g))
            except Exception: ok = None
        out.append(bool(float(np.linalg.norm((pp[k][0] - pp[k][1])[:2])) <= 0.05) if ok is None else ok)
    return out


def _req_flush(rq, env, gm, pp, bp, ep, lang, vtag, seed):
    """REQDUMP 用: 離してから貯めた画面を、いま(物が落ち着いた後)まだ満たしていない最初の組を正解にして書き出す。全部満たしていれば捨てる。"""
    buf, rq["buf"] = rq["buf"], []
    if not buf: return
    ref = next((x["sat"] for x in buf if x["d"] >= 8), None) or _req_sat(env, gm, pp)   # 離した直後(1・4 step 後)は物がまだ落ち着いていない → 8 step 以降の最初の画面の判定を借りる
    Path(REQDUMP).mkdir(parents=True, exist_ok=True)
    for b in buf:
        sat = b["sat"] if b["d"] >= 8 else ref; out = [k for k, v in enumerate(sat) if not v]
        if not out: continue
        k = out[0]
        pts = {"obj": b["pp"][k][0], "eef": b["eef"], "tgt": b["pp"][k][1]}; pix = {}; dep = {}
        for kk, v in pts.items(): q = b["cm"] @ np.append(v, 1.0); pix[kk] = [float(q[1] / q[2]), float(q[0] / q[2])]; dep[kk] = float(q[2])   # (行, 列)。cam_gen7.py と同じ(丸めない)
        np.savez_compressed(Path(REQDUMP) / f"{bp.stem[:100]}_s{seed}_{ep}_t{b['st']}.npz", image=b["im"], wrist=b["wr"], cm=b["cm"], state=b["state"],
                            meta=json.dumps({"task": bp.stem, "ep": int(ep), "t": int(b["st"]), "instruction": lang, "obj_name": gm[k][0], "region": gm[k][1], "grasped": False, "pix_rowcol": pix, "pix_depth": dep,
                                             "world": {kk: v.tolist() for kk, v in pts.items()}, "cond": vtag, "seed": int(seed), "rel": int(b["rel"]), "sat": sat, "pairs": gm, "grip": b["q"]}))
        rq["n"] += 1


def _obs_noise(obs):
    if OBS_NOISE <= 0:
        return obs
    out = {}
    for k, v in obs.items():
        is_img = "image" in k or "rgb" in k
        if (NOISE_ONLY == "image" and not is_img) or (NOISE_ONLY == "nonimage" and is_img):
            out[k] = v
            continue
        if is_img:
            out[k] = np.clip(v + _NRNG.normal(0, OBS_NOISE * 255, v.shape), 0, 255).astype(v.dtype)
        else:
            out[k] = (v + _NRNG.normal(0, OBS_NOISE, np.shape(v))).astype(np.asarray(v).dtype)
    return out
# ★ boxでは本選リポは /work/finrepo。Macのパスをハードコードしていたせいで compe.t3 が
#   解決できず T3 対応評価が丸ごと空振りした(box実測 ModuleNotFoundError)。環境変数で上書き可。
FIN = Path(os.environ.get("PARC_FIN", str(Path.home() / "dev/PARC2026_final")))
sys.path.insert(0, str(R)); sys.path.insert(0, str(R / "work")); sys.path.insert(0, str(FIN))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bddl-dir", default=str(R / "work/t3_bal"))
    ap.add_argument("--server-url", default="http://localhost:8011")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--only-solved", default="",
                    help="このディレクトリに npz がある（＝手続き的方策で解けた）タスクだけ")
    ap.add_argument("--out", default="")
    ap.add_argument("--watch-file", default="",
                    help="task\tep の一覧。指定した (task, ep) だけ実行する")
    ap.add_argument("--video-dir", default="", help="agentview の mp4 を保存する")
    # ★ 公式は reset のあとに **.pruned_init を必ず流し込む**
    #   (PARC2026_final/pipeline/rollout.py:162-164)。これを省くと BDDL から
    #   サンプルした初期状態で走ることになり、公式4タスクの alphabet_soup は
    #   **方策と無関係に必ず0**になる(EEが1m以上近づいていないのに obj_moved が
    #   別モデルでも同値 0.8387 ＝物体の落下。独立監査2体が別々に指摘)。
    #   物差しの取り替えではなく、目盛りが公式とずれているのを直すもの。
    ap.add_argument("--init-dir", default="",
                    help="公式の .pruned_init があるディレクトリ。指定すると各エピソードで注入する")
    # ★ 10/08 物差し「同じ課題・初めて見る条件」(ユーザー方針: 出題を予測できるなら過学習。T3 は既知タスク・未知ドメイン)。
    #   各エピソードで、順方向の人手デモの終わりの状態(学習と同じ作り方)を学習に使っていない種でずらし、見た目の変種
    #   (照明/背景 × カメラ × ノイズ)の環境で測る。D 型(bddl から配置)は種だけ変える。teacher_x の道具を使う
    ap.add_argument("--cond", action="store_true", help="同じ課題・初めて見る条件(ずらし + 見た目の変種)で測る")
    ap.add_argument("--train-cond", action="store_true", help="--cond と同じ道具で、学習と同じ条件(終わりの状態そのまま・素の見た目)。学べているかの確認")
    ap.add_argument("--cond-hard", action="store_true", help="厳しい cond: 照明/背景+カメラ+ノイズを必ず全部 + --init-dir の公式風 init(学習に使っていない種で合成)")
    ap.add_argument("--cond-seed", type=int, default=900, help="条件の乱数の種(学習は 0〜499 を使った)")
    ap.add_argument("--meta", default=str(R / "work/t3_train/BENCH.json"))
    a = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "glfw")


    from compe.t3.register import _install_table_contact_guard
    _install_table_contact_guard()
    TX = None  # ★ teacher_x は compe(PARC2026_pre 側)を先に読むので、接触の守りを入れた後に読む
    if a.train_cond or a.cond_hard:
        a.cond = True
    if a.cond:
        import random as _random
        sys.path.insert(0, str(R / "work/teacher"))
        _argv = sys.argv; sys.argv = [sys.argv[0]]
        import teacher_x as TX  # noqa: E402
        sys.argv = _argv
        _meta = json.load(open(a.meta)); _rng = _random.Random(a.cond_seed)
    print("★ contact guard 有効（公式と同じ成功判定）", flush=True)
    from libero.libero.envs import OffScreenRenderEnv
    __import__("sys").path.insert(0, __import__("os").path.expanduser("~/dev/PARC2026_pre/work")); __import__("macfix").install()   # ★ 11/18 Mac の真っ黒な描画の当て布(測定専用)
    from pipeline.remote_policy import RemotePolicyClient as RemotePolicy

    bddls = sorted(Path(a.bddl_dir).glob("*.bddl"))
    if a.only_solved:
        solved = {p.stem for p in Path(a.only_solved).glob("*.npz")}
        bddls = [p for p in bddls if p.stem in solved]
        print(f"解けたタスクだけに限定: {len(bddls)} 件")
    if a.limit and a.limit < len(bddls):
        idx = sorted({round(i * (len(bddls) - 1) / (a.limit - 1)) for i in range(a.limit)})
        bddls = [bddls[i] for i in idx]

    watch = {}
    if a.watch_file:
        for l in Path(a.watch_file).read_text().splitlines():
            if not l.strip(): continue
            t, e = l.rsplit("\t", 1)
            watch.setdefault(t, set()).add(int(e))
        bddls = [p for p in bddls if p.stem in watch]
        print(f"観察対象に限定: {len(bddls)} タスク")
    if a.video_dir:
        Path(a.video_dir).mkdir(parents=True, exist_ok=True)
    pol = _Replay(REPLAY) if REPLAY else RemotePolicy(server_url=a.server_url, timeout_sec=180)
    n_ok = n_try = 0
    rows = []
    for bi, bp in enumerate(bddls, 1):
        text = bp.read_text()
        lang = re.search(r"\(:language\s+(.*?)\)\s*\n", text, re.S)
        lang = " ".join(lang.group(1).split()) if lang else ""
        # ★ 指示文の言い換え実験(2026-08-31)。公式T3の指示は "take X off/out of Y and
        #   put it back on the table <空間修飾>" という、LIBERO-plusコーパス2,070文中
        #   7文しか存在しない言い回し。方策が学習時に一度も見ていない形なので、
        #   コーパスに馴染んだ "pick up the X and place it on the table" へ写す。
        #   PARC_LANG_MODE: raw(既定) / plain(修飾を落とす) / pickup(コーパス形)
        _lm = os.environ.get("PARC_LANG_MODE", "raw")
        if _lm != "raw" and lang:
            m_ = re.match(r"take the (.+?) (?:out of|off the top of|off) the .+?"
                          r" and (?:put it back|place it) on the table(.*)$", lang)
            if m_:
                obj_, sp_ = m_.group(1), m_.group(2).strip()
                if _lm == "plain":
                    lang = f"pick up the {obj_} and place it on the table"
                elif _lm == "pickup":
                    lang = f"pick up the {obj_} and place it on the table {sp_}".strip()
            print(f"  [lang:{_lm}] {lang}", flush=True)
        ooi = set(re.search(r"\(:obj_of_interest(.*?)\)", text, re.S).group(1).split()) \
            if re.search(r"\(:obj_of_interest(.*?)\)", text, re.S) else set()
        inits = None
        if a.init_dir:
            import torch
            ip = Path(a.init_dir) / f"{bp.stem}.pruned_init"
            if ip.exists():
                try:
                    inits = torch.load(ip, weights_only=False)
                except Exception as e:
                    print(f"[{bi}] init 読めず {type(e).__name__}")
            else:
                print(f"[{bi}] init 無し {ip.name[:60]}")
        try:
            # ★ 公式は 128×128（pipeline/config.py の camera_height/width の既定）。
            #   256 で作ると本番と条件が変わる。A/B は成立するが絶対値が揃わない。
            env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=CAM,
                                     camera_widths=CAM)
        except Exception as e:
            print(f"[{bi}] 環境作成に失敗 {type(e).__name__}"); continue
        for ep in range(a.episodes):
            if watch and ep not in watch.get(bp.stem, set()):
                continue
            n_try += 1
            frames = [] if a.video_dir else None
            vtag = ""
            if TX is not None:
                try:
                    if a.train_cond:
                        raise StopIteration
                    env.close(); env, vtag = TX.make_vis_env(bp, _rng, 1000 + ep, force=a.cond_hard)
                except StopIteration:
                    vtag = "train"
                except Exception as e:
                    print(f"  変種の環境を作れない {type(e).__name__}"); env = OffScreenRenderEnv(bddl_file_name=str(bp), camera_heights=CAM, camera_widths=CAM)
                src = _meta.get(bp.stem, {}).get("source", "")
                _ends = TX.end_states(src) if (bp.stem[:1] in "AE" and src and not a.cond_hard) else []
                if not _ends:
                    env.seed(a.cond_seed * 10 + ep)
            obs = env.reset()
            dim = env.robots[0].action_dim
            if inits is not None and len(inits):
                env.sim.set_state_from_flattened(np.asarray(inits[ep % len(inits)]))
                env.sim.forward()
            if TX is not None and _ends and a.train_cond:
                env.reset(); env.sim.set_state_from_flattened(_ends[ep % len(_ends)]); env.sim.forward()
                for _ in range(10):
                    obs, _, _, _ = env.step(np.zeros(dim))
            elif TX is not None and _ends:
                for _t in range(6):   # 終わりの状態 + 学習に無い種のずらし(落ち着かなければ引き直す)
                    env.reset(); env.sim.set_state_from_flattened(_ends[_rng.randrange(len(_ends))]); env.sim.forward()
                    _mv = TX.jitter_state(env, _rng, 0.03, 0.35)
                    for _ in range(10):
                        obs, _, _, _ = env.step(np.zeros(dim))
                    if max(float(np.abs(env.sim.data.qpos[ad:ad + 3] - p_).max()) for ad, p_ in _mv) <= 0.015:
                        break
                vtag += "|jit"
            # ★ 公式も zero action を 10step 踏んでから測り始める(rollout.py:171-180)
            for _ in range(10):
                obs, _, _, _ = env.step(np.zeros(dim))
            # ★ 成功/失敗だけでなく「どこまで行けたか」を測る。
            #   0% でも、物体に近づいた/持ち上げた/目標へ寄せた が分かれば
            #   学習が方向として効いているかを判定できる。
            gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S)
            gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
            obj_name, region = (gm[0] if gm else ("", ""))
            try:
                tgt = np.asarray(env.sim.data.get_site_xpos(region)).copy()
            except Exception:
                tgt = None
            o0 = np.asarray(obs.get(f"{obj_name}_pos", np.zeros(3))).copy()
            lift_max = 0.0; ee_min = 9.9
            init = {k[:-4]: np.asarray(obs[k]).copy() for k in obs
                    if k.endswith("_pos") and not k.startswith("robot0")
                    and not k.endswith("_to_robot0_eef_pos") and k[:-4] not in ooi}
            if FXGT and a.out and bp.stem[:2] == "F_":   # ★ 11/21 測定専用: 什器の本当の点。状態は読むだけ(シムを進めない・乱数を引かない)
                try:
                    if str(R / "work/t3lite") not in sys.path:
                        sys.path.insert(0, str(R / "work/t3lite"))
                    import fx_pts as _FP
                    from robosuite.utils.camera_utils import get_camera_transform_matrix as _gctm
                    _fm, _fA, _fB, _fy = _FP.points(env.sim, text); _fi = np.asarray(obs["agentview_image"])
                    Path(FXGT).mkdir(parents=True, exist_ok=True)
                    with open(Path(FXGT) / (Path(a.out).stem + ".jsonl"), "a") as _ff:
                        _ff.write(json.dumps({"task": bp.stem, "ep": ep, "vtag": vtag, "mode": int(_fm), "A": None if _fA is None else [float(v) for v in _fA],
                                              "B": None if _fB is None else [float(v) for v in _fB], "yaw": float(_fy), "eef": [float(v) for v in obs["robot0_eef_pos"]],
                                              "hw": [int(_fi.shape[0]), int(_fi.shape[1])], "cam": _gctm(env.sim, "agentview", _fi.shape[0], _fi.shape[1]).tolist()}, ensure_ascii=False) + "\n")
                except Exception as _fe:
                    print(f"  fxgt 失敗 {type(_fe).__name__}: {_fe}", flush=True)
            if REPLAY: pol.set(bp.stem, ep); _rp = {"d": {n: [] for n in init}, "ee": 0.0, "con": {}, "op": [], "gw": []}; _oi0 = {k[:-4]: np.asarray(obs[k]).copy() for k in obs if k.endswith("_pos") and not k.startswith("robot0") and not k.endswith("_to_robot0_eef_pos") and k[:-4] in ooi}; _rp["o"] = {n: [] for n in _oi0}
            pol.reset(instruction=lang, seed=42 + ep)
            disp, done, t0 = {}, False, time.time()
            _ph, _off = 0, np.zeros(3)
            if GT_DUMP:   # ★ 11/04 位置当ての正解付き問題集: 最初の画面(送るのと同じ生の画像)と、目標の物・置き場所の画面上の位置(agentview のカメラ行列で投影)
                from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
                _im = np.asarray(obs["agentview_image"]); _h, _w = _im.shape[:2]
                _M = get_camera_transform_matrix(env.sim, "agentview", _h, _w)
                _pts = {"obj": np.asarray(obs.get(f"{obj_name}_pos", o0), np.float64), "eef": np.asarray(obs["robot0_eef_pos"], np.float64)}
                if tgt is not None:
                    _pts["tgt"] = np.asarray(tgt, np.float64)
                _pix = {k: project_points_from_world_to_camera(v[None], _M, _h, _w)[0].tolist() for k, v in _pts.items()}
                Path(GT_DUMP).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(GT_DUMP) / f"{bp.stem[:120]}_ep{ep}.npz", image=_im, wrist=np.asarray(obs["robot0_eye_in_hand_image"]),
                                    meta=json.dumps({"task": bp.stem, "ep": ep, "instruction": lang, "obj_name": obj_name, "region": region,
                                                     "pix_rowcol": _pix, "world": {k: v.tolist() for k, v in _pts.items()}}))
            _gd = [] if GDUMP else None
            _rq = {"cl": 0, "rel": [], "p0": None, "n": 0, "buf": []} if (REQDUMP and len(gm) >= 2) else None
            _tj = [] if TRAJ_DIR else None   # ★ 11/11 採点の滑らかさ 9 項目を手元で出すための軌跡(手先の位置・姿勢・関節)
            if os.environ.get("PARC_CAM_FILE"):   # 測定(11/16): 本当のカメラ行列をファイルへ。視点の摂動で逆投影が外れる分の上限を測る。採点には無い情報
                from robosuite.utils.camera_utils import get_camera_transform_matrix as _gcm
                _e = env.env if hasattr(env, "env") else env
                open(os.environ["PARC_CAM_FILE"], "w").write(json.dumps(_gcm(_e.sim, "agentview", 128, 128).tolist()))
            for st in range(a.max_steps):
                if REPLAY and (pol.A is None or st >= len(pol.A)): st -= 1; break
                _o = _obs_noise(obs)
                if _rq is not None:   # 離した = 指の開きが 5 step 以上 0.03 未満だった後に 0.036 を超えた(物がどれも 3cm 動いていない間は数えない)。離してから 1・4・8・14・22 step 後の画面を貯め、22 step 後(か次の離し・最後の step)に正解を決めて書く
                    _q = float(obs["robot0_gripper_qpos"][0]); _pp = []
                    for _on, _rn in gm:
                        _po = obs.get(_on + "_pos")
                        try: _pt = np.asarray(env.sim.data.get_site_xpos(_rn), np.float64).copy()
                        except Exception: _pt = obs.get(_rn + "_pos")
                        _pp.append(None if _po is None or _pt is None else (np.asarray(_po, np.float64).copy(), np.asarray(_pt, np.float64).copy()))
                    if all(v is not None for v in _pp):
                        if _rq["p0"] is None: _rq["p0"] = [v[0] for v in _pp]
                        _mv = max(float(np.linalg.norm(v[0] - w)) for v, w in zip(_pp, _rq["p0"]))
                        if _q < 0.03: _rq["cl"] += 1
                        elif _q > 0.036:
                            if _rq["cl"] >= 5 and _mv > 0.03 and len(_rq["rel"]) < 3:
                                _req_flush(_rq, env, gm, _pp, bp, ep, lang, vtag, a.cond_seed); _rq["rel"].append(st)
                            _rq["cl"] = 0
                        if _rq["rel"]:
                            _d = st - _rq["rel"][-1]
                            if _d in (1, 4, 8, 14, 22) and _q > 0.03:
                                from robosuite.utils.camera_utils import get_camera_transform_matrix as _gcm2
                                _im = np.asarray(_o["agentview_image"]).copy()
                                _rq["buf"].append({"st": st, "rel": _rq["rel"][-1], "im": _im, "wr": np.asarray(_o["robot0_eye_in_hand_image"]).copy(), "cm": _gcm2(env.sim, "agentview", _im.shape[0], _im.shape[1]),
                                                   "state": np.asarray(env.sim.get_state().flatten()), "pp": _pp, "d": _d, "sat": _req_sat(env, gm, _pp), "eef": np.asarray(obs["robot0_eef_pos"], np.float64).copy(), "q": _q})
                            if _d == 22 or st == a.max_steps - 1: _req_flush(_rq, env, gm, _pp, bp, ep, lang, vtag, a.cond_seed)
                if _gd is not None:   # 方策に渡す観測と同じ step の本当の状態
                    _ee = np.asarray(obs["robot0_eef_pos"], np.float64); _r = []
                    for _on, _rn in gm:
                        _po = obs.get(_on + "_pos")
                        try: _pt = np.asarray(env.sim.data.get_site_xpos(_rn), np.float64)
                        except Exception: _pt = obs.get(_rn + "_pos")
                        _r.append([9.0, 9.0, 9.0] if _po is None or _pt is None else [float(np.linalg.norm((np.asarray(_po) - _pt)[:2])), float(np.asarray(_po)[2] - np.asarray(_pt)[2]), float(np.linalg.norm(_ee - np.asarray(_po)))])
                    _gd.append((_r, float(obs["robot0_gripper_qpos"][0])))
                if ORACLE_GOAL:   # ★ 11/03 上限の試し(t3lite): 掴む物の本当の位置 → 持ち上がったら置き場所(+掴んだときの手先のずれ)を送る。採点には無い情報
                    _op = np.asarray(obs.get(f"{obj_name}_pos", o0), np.float32)
                    if _ph == 0 and _op[2] - o0[2] > 0.02 and tgt is not None:
                        _ph, _off = 1, np.asarray(obs["robot0_eef_pos"], np.float32) - _op
                    # 公式の通信部品は観測を 6 項目に絞る(POLICY_OBS_KEYS)→ 観測に混ぜず別の窓口 /oracle へ
                    import urllib.request as _ur
                    _tv = (_op if _ph == 0 else np.asarray(tgt, np.float32) + _off).astype(float).tolist()
                    if os.environ.get("PARC_ORACLE_GOAL") == "1" and os.environ.get("PARC_ORACLE_FULL") == "1":   # 道具の手の上限: 物と置き場所をそのまま
                        # ★ 11/04 置き場所が物(On x plate_1)のとき get_site_xpos は失敗して tgt が None → 物の位置を使う(持ったまま時間切れの測定の穴)
                        _t2 = tgt if tgt is not None else obs.get(f"{region}_pos")
                        _tv = {"obj": _op.astype(float).tolist(), "tgt": (np.asarray(_t2, float).tolist() if _t2 is not None else None), "quat": np.asarray(obs.get(f"{obj_name}_quat", [0, 0, 0, 1]), float).tolist()}
                    _ur.urlopen(_ur.Request(a.server_url.rstrip("/") + "/oracle", data=json.dumps(_tv).encode(),
                                            headers={"Content-Type": "application/json"}), timeout=30).read()
                act = np.asarray(pol.get_action(_o), np.float64)
                if ACT_SCALE != 1.0:   # ★ 後段補正の A/B: 並進(0:3)だけ倍率、OSC の入力範囲 [-1,1] に収める
                    act[:3] = np.clip(act[:3] * ACT_SCALE, -1.0, 1.0)
                if ACT_NOISE > 0:
                    act = act + _NRNG.normal(0, ACT_NOISE, act.shape)
                obs, _, done, _ = env.step(act)
                if TRACE:   # ★ 11/03 掴みの壁の診断: 毎手の手先・物・グリッパ
                    _opn = np.asarray(obs.get(f"{obj_name}_pos", o0))
                    TRACE.write(json.dumps({"task": bp.stem, "ep": ep, "t": st, "eef": np.round(obs["robot0_eef_pos"], 4).tolist(),
                                            "obj": np.round(_opn, 4).tolist(), "obj_name": obj_name, "grip_act": float(act[6]),
                                            "grip_q": np.round(obs["robot0_gripper_qpos"], 4).tolist(), "act": np.round(act[:6], 3).tolist()}) + "\n")
                if _tj is not None:
                    _tj.append(np.concatenate([obs["robot0_eef_pos"], obs["robot0_eef_quat"], obs["robot0_joint_pos"], act[:7]]))
                if frames is not None:
                    frames.append(np.concatenate([np.asarray(obs["agentview_image"])[::-1], np.asarray(obs["robot0_eye_in_hand_image"])[::-1]], axis=1) if "robot0_eye_in_hand_image" in obs else np.asarray(obs["agentview_image"])[::-1])   # ★ 11/19 目視用に手首の絵を右に並べる
                for n, p0 in init.items():
                    c = obs.get(n + "_pos")
                    if c is None: continue
                    d = float(np.sum(np.abs(np.asarray(c) - p0)))
                    if d > disp.get(n, 0.0): disp[n] = d
                op = np.asarray(obs.get(f"{obj_name}_pos", o0))
                lift_max = max(lift_max, float(op[2] - o0[2]))
                ee_min = min(ee_min, float(np.linalg.norm(
                    np.asarray(obs["robot0_eef_pos"]) - op)))
                if REPLAY:
                    for n, p0 in init.items():
                        c = obs.get(n + "_pos"); _rp["d"][n].append(0.0 if c is None else float(np.sum(np.abs(np.asarray(c) - p0))))
                    for n, p0 in _oi0.items(): _rp["o"][n].append(float(np.sum(np.abs(np.asarray(obs[n + "_pos"]) - p0))))
                    _rp["ee"] = max(_rp["ee"], float(np.abs(np.asarray(obs["robot0_eef_pos"]) - pol.A[st, :3]).max()))
                    _rp["op"].append([round(float(v), 4) for v in op]); _rp["gw"].append(round(float(obs["robot0_gripper_qpos"][0]), 4)); _rp.setdefault("g2", []).append([round(float(v), 5) for v in obs["robot0_gripper_qpos"][:2]])
                    if os.environ.get("PARC_T3_RAY"):   # 測定専用(11/22): 指の閉じる線の上で、物の壁が手の中心からどこにあるか(光線で実物の形から)。開いた指で物の近くにいる step だけ
                        import mujoco as _mj
                        from scipy.spatial.transform import Rotation as _Rt2
                        _M = env.sim.model._model; _D = env.sim.data._data
                        _e2 = np.asarray(obs["robot0_eef_pos"], np.float64); _g0 = float(obs["robot0_gripper_qpos"][0])
                        if _g0 > .03 and np.linalg.norm(_e2[:2] - op[:2]) < .09 and abs(_e2[2] - op[2]) < .25:
                            _R2 = _Rt2.from_quat(np.asarray(obs["robot0_eef_quat"], np.float64)); _u = _R2.apply([0, 1.0, 0]); _w = _R2.apply([1.0, 0, 0])
                            if _u[:2] @ (_e2[:2] - np.asarray(op[:2], np.float64)) < 0: _u = -_u   # 外向き(物の中心 → 手)
                            _gs = [g for g in range(_M.ngeom) if (_M.body(int(_M.geom_bodyid[g])).name or "").startswith(obj_name) and _M.geom_contype[g] + _M.geom_conaffinity[g] > 0]
                            def _ray(pp, vv):
                                bd = -1.0
                                for g in _gs:
                                    dd = _mj.mj_rayMesh(_M, _D, g, pp, vv, None) if _M.geom_type[g] == _mj.mjtGeom.mjGEOM_MESH else _mj.mju_rayGeom(_D.geom_xpos[g], _D.geom_xmat[g], _M.geom_size[g], pp, vv, int(_M.geom_type[g]), None)
                                    if dd >= 0 and (bd < 0 or dd < bd): bd = dd
                                return bd
                            _di, _do = [], []
                            for _s in (-.007, 0.0, .007):
                                for _h in (-.010, -.005, 0.0):
                                    _p0 = _e2 + _s * _w + np.array([0, 0, _h])
                                    _a = _ray(_p0 + .045 * _u, -_u); _b = _ray(_p0 - .045 * _u, _u)
                                    if 0 <= _a < .09: _do.append(_a)
                                    if 0 <= _b < .09: _di.append(_b)
                            _rp.setdefault("ray", []).append([st, round(1000 * min(_di), 2) if _di else -1, round(1000 * min(_do), 2) if _do else -1, round(float(np.degrees(np.arctan2(_u[1], _u[0]))), 1), (round(float(np.degrees(np.arctan2(_D.xmat[int(_M.geom_bodyid[_gs[0]])].reshape(3, 3)[1, 0], _D.xmat[int(_M.geom_bodyid[_gs[0]])].reshape(3, 3)[0, 0]))), 1) if _gs else 0.0)])   # 5 つ目 = 物の body の向き(yaw・度。取っ手の向きの真値用 11/23)
                    _rd = os.environ.get("PARC_T3_RDBG", "")   # 測定専用(11/22): <課題名の一部>:<ep>:<t0>:<t1> の間、物の位置・傾き・支えの動き・物の接触を 1 step ずつ出す
                    if _rd:
                        _rk, _re, _r0, _r1 = _rd.split(":")
                        if _rk in bp.stem and (int(_re) < 0 or int(_re) == ep) and int(_r0) <= st <= int(_r1):
                            from scipy.spatial.transform import Rotation as _Rt
                            _q = np.asarray(obs[obj_name + "_quat"], np.float64); _zax = _Rt.from_quat(_q).apply([0, 0, 1.0]); _tl = float(np.degrees(np.arccos(np.clip(_zax[2], -1, 1))))
                            _e = np.asarray(obs["robot0_eef_pos"]); _g = np.asarray(obs["robot0_gripper_qpos"][:2]); _ez = _Rt.from_quat(np.asarray(obs["robot0_eef_quat"], np.float64)).apply([0, 0, 1.0])
                            _ot = {n: (np.asarray(obs[n + "_pos"]) - p0) * 1000 for n, p0 in list(init.items()) + list(_oi0.items()) if n != obj_name and obs.get(n + "_pos") is not None}
                            _ot = {n: v for n, v in _ot.items() if np.abs(v).max() > 0.05}
                            _cs = []
                            for _ci in range(env.sim.data.ncon):
                                _c = env.sim.data.contact[_ci]; _b1 = env.sim.model.body_id2name(env.sim.model.geom_bodyid[_c.geom1]) or ""; _b2 = env.sim.model.body_id2name(env.sim.model.geom_bodyid[_c.geom2]) or ""
                                if _b1.startswith(obj_name) != _b2.startswith(obj_name):
                                    _ob = _b2 if _b1.startswith(obj_name) else _b1; _cs.append(f"{_ob[-16:]}@({(_c.pos[0]-op[0])*1000:+.0f},{(_c.pos[1]-op[1])*1000:+.0f},{(_c.pos[2]-op[2])*1000:+.0f})")
                            print(f"RDBG t{st:3d} 指 {_g[0]*1000:5.1f}/{-_g[1]*1000:5.1f} 手−物 ({(_e[0]-op[0])*1000:+6.1f},{(_e[1]-op[1])*1000:+6.1f},{(_e[2]-op[2])*1000:+6.1f}) 手の傾き {np.degrees(np.arccos(np.clip(abs(_ez[2]), 0, 1))):4.1f}度 物 ({(op[0]-o0[0])*1000:+6.1f},{(op[1]-o0[1])*1000:+6.1f},{(op[2]-o0[2])*1000:+6.1f}) 傾き {_tl:4.1f}度 | " + " ".join(f"{n[:10]}({v[0]:+.1f},{v[1]:+.1f},{v[2]:+.1f})" for n, v in _ot.items()) + " | " + " ".join(sorted(set(_cs))[:8]), flush=True)
                    _mm = env.sim.model
                    for _ci in range(env.sim.data.ncon):
                        _c = env.sim.data.contact[_ci]; _b1 = _mm.body_id2name(_mm.geom_bodyid[_c.geom1]) or ""; _b2 = _mm.body_id2name(_mm.geom_bodyid[_c.geom2]) or ""
                        for _x, _y in ((_b1, _b2), (_b2, _b1)):
                            for n in list(init) + list(_oi0):
                                if _x.startswith(n) and not _y.startswith(n): _rp["con"].setdefault(f"{n}|{_y}", st)
                if done: break
            if frames:
                # ★ imageio/pyav は h264 エンコーダ無しで落ちる。cv2 の mp4v を使う
                import cv2
                vf = Path(a.video_dir) / f"{bp.stem[:80]}__ep{ep}.mp4"
                h_, w_ = frames[0].shape[:2]
                vw = cv2.VideoWriter(str(vf), cv2.VideoWriter_fourcc(*"mp4v"), 20, (w_, h_))
                for fr_ in frames:
                    vw.write(cv2.cvtColor(fr_, cv2.COLOR_RGB2BGR))
                vw.release()
                print(f"  動画 {vf.name}")
            col = any(v > 0.001 for v in disp.values())
            if _gd is not None:
                Path(GDUMP).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(GDUMP) / f"{n_try:04d}.npz", P=np.asarray([g_[0] for g_ in _gd], np.float32).reshape(len(_gd), len(gm), 3), grip=np.asarray([g_[1] for g_ in _gd], np.float32),
                                    meta=json.dumps({"task": bp.stem, "ep": ep, "done": bool(done), "collided": bool(col), "steps": len(_gd), "pairs": gm}))
            if _tj:
                Path(TRAJ_DIR).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(TRAJ_DIR) / f"{bp.stem[:120]}_ep{ep}.npz", traj=np.asarray(_tj, np.float64),
                                    meta=json.dumps({"task": bp.stem, "ep": ep, "done": bool(done), "collided": bool(col), "steps": st + 1, "lift": lift_max}))
            if REPLAY and os.environ.get("PARC_T3_REPLAY_OUT") and pol.A is not None:
                _mt = json.loads(str(np.load(pol.d / f"{bp.stem[:120]}_ep{ep}.npz", allow_pickle=True)["meta"]))
                with open(os.environ["PARC_T3_REPLAY_OUT"], "a") as _rf:
                    _rf.write(json.dumps({"task": bp.stem, "ep": ep, "cond": vtag, "done": bool(done), "collided": bool(col), "steps": st + 1, "rec": _mt, "eef_err": _rp["ee"],
                                          "dmax": {n: (round(max(v), 5) if v else 0.0) for n, v in _rp["d"].items()}, "ser": {n: [round(x, 5) for x in v] for n, v in _rp["d"].items() if v and max(v) > 2e-4},
                                          "con": _rp["con"], "ooi": sorted(ooi), "oser": {n: [round(x, 5) for x in v] for n, v in _rp["o"].items()}, "obj": obj_name, "region": region, "tgt0": None if tgt is None else np.asarray(tgt, float).round(4).tolist(),
                                          "init": {n: np.asarray(p0, float).round(4).tolist() for n, p0 in init.items()}, "obj0": np.asarray(o0, float).round(4).tolist(), "op": _rp["op"], "gw": _rp["gw"], "g2": _rp.get("g2", []), "ray": _rp.get("ray", [])}, ensure_ascii=False) + "\n")
            ok = bool(done) and not col
            n_ok += ok
            op = np.asarray(obs.get(f"{obj_name}_pos", o0))
            rows.append({"task": bp.stem, "ep": ep, "done": bool(done), "cond": vtag,
                         "collided": col, "steps": st + 1, "sec": time.time() - t0,
                         "col_objs": {k_: round(float(v_), 4) for k_, v_ in disp.items() if v_ > 0.001},   # ★ 11/22 どの物が 1mm 超動いたか(診断用)
                         "obj_moved": float(np.linalg.norm(op - o0)),
                         "obj_lift_max": lift_max,
                         "ee_to_obj_min": ee_min,
                         "obj_to_target": float(np.linalg.norm(op - tgt)) if tgt is not None else -1.0,
                         "obj_to_target0": float(np.linalg.norm(o0 - tgt)) if tgt is not None else -1.0,
                         "obj0": np.asarray(o0, float).round(4).tolist(), "tgt0": (np.asarray(tgt, float).round(4).tolist() if tgt is not None else None)})   # ★ 11/18 狙いの点との照合用
        env.close()
        print(f"[{bi}/{len(bddls)}] {bp.stem[:46]} 累計 {n_ok}/{n_try} = "
              f"{n_ok/n_try*100:.0f}%", flush=True)
        if a.out:   # 途中で止めても先頭の分が残るよう毎課題書く
            Path(a.out).write_text(json.dumps(rows, indent=1))
        if STOP_AFTER and bi >= STOP_AFTER:
            break
    print(f"\n★ 成功 {n_ok}/{n_try} = {n_ok/max(n_try,1)*100:.1f}%")
    nd = sum(1 for r in rows if r["done"])
    print(f"  done が立った {nd} / 衝突で落ちた {sum(1 for r in rows if r['done'] and r['collided'])}")
    print(f"  step 使い切り {sum(1 for r in rows if r['steps'] >= a.max_steps)}/{len(rows)}")
    import statistics as _st
    def med(k): 
        v=[r[k] for r in rows if r.get(k) is not None and r[k] >= 0]
        return _st.median(v) if v else float("nan")
    print("\n=== どこまで行けたか（0% でも進捗が分かる指標）===")
    print(f"  EE が物体に最接近した距離 中央値 {med('ee_to_obj_min'):.3f} m")
    print(f"  物体の移動量 中央値           {med('obj_moved'):.3f} m")
    print(f"  物体の最大持ち上げ 中央値     {med('obj_lift_max'):+.3f} m")
    print(f"  目標までの距離 開始 {med('obj_to_target0'):.3f} → 終了 {med('obj_to_target'):.3f} m")
    print(f"  掴めた（3cm以上持ち上げ） {sum(1 for r in rows if r['obj_lift_max']>0.03)}/{len(rows)}")
    print(f"  物体に触れた（EE 5cm以内） {sum(1 for r in rows if r['ee_to_obj_min']<0.05)}/{len(rows)}")
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
