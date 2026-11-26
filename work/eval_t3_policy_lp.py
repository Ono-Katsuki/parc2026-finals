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
    pol = RemotePolicy(server_url=a.server_url, timeout_sec=180)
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
        # ★ 11/02 eval_t3_policy_lp.py(言い換えの試験用の写し、元のファイルは評価レーンが使うので触らない):
        #   syn = 動詞・前置詞だけを言い換える(物の名前はそのまま)。本番の T3 の摂動「指示文」で暗記版が固まるかを見る。
        #   polite = 文頭に please を付けるだけ。t3_lang_probe.sh から。
        if _lm == "syn" and lang:
            _MAP = {"pick up": "grab", "take": "remove", "put": "set", "place": "put", "out of": "from", "off": "from"}
            lang = re.sub(r"\b(pick up|take|put|place|out of|off)\b", lambda mm: _MAP[mm.group(1)], lang)
        elif _lm == "polite" and lang:
            lang = "please " + lang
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
            pol.reset(instruction=lang, seed=42 + ep)
            disp, done, t0 = {}, False, time.time()
            for st in range(a.max_steps):
                act = np.asarray(pol.get_action(_obs_noise(obs)), np.float64)
                if ACT_SCALE != 1.0:   # ★ 後段補正の A/B: 並進(0:3)だけ倍率、OSC の入力範囲 [-1,1] に収める
                    act[:3] = np.clip(act[:3] * ACT_SCALE, -1.0, 1.0)
                if ACT_NOISE > 0:
                    act = act + _NRNG.normal(0, ACT_NOISE, act.shape)
                obs, _, done, _ = env.step(act)
                if frames is not None:
                    frames.append(np.asarray(obs["agentview_image"])[::-1])
                for n, p0 in init.items():
                    c = obs.get(n + "_pos")
                    if c is None: continue
                    d = float(np.sum(np.abs(np.asarray(c) - p0)))
                    if d > disp.get(n, 0.0): disp[n] = d
                op = np.asarray(obs.get(f"{obj_name}_pos", o0))
                lift_max = max(lift_max, float(op[2] - o0[2]))
                ee_min = min(ee_min, float(np.linalg.norm(
                    np.asarray(obs["robot0_eef_pos"]) - op)))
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
            ok = bool(done) and not col
            n_ok += ok
            op = np.asarray(obs.get(f"{obj_name}_pos", o0))
            rows.append({"task": bp.stem, "ep": ep, "done": bool(done), "cond": vtag,
                         "collided": col, "steps": st + 1, "sec": time.time() - t0,
                         "obj_moved": float(np.linalg.norm(op - o0)),
                         "obj_lift_max": lift_max,
                         "ee_to_obj_min": ee_min,
                         "obj_to_target": float(np.linalg.norm(op - tgt)) if tgt is not None else -1.0,
                         "obj_to_target0": float(np.linalg.norm(o0 - tgt)) if tgt is not None else -1.0})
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
