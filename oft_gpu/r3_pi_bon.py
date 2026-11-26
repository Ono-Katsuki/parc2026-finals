#!/usr/bin/env python3
"""★ 10/31 T2 の残りの穴を π で何度も試す(採点の条件 init 0・seed 42 のまま、回ごとに初期ノイズの定数 PARC_GOLDEN を変える)。
records/2026-10-30/r3x.md。ユーザーの指示。
π のサーバは seed を捨てるのでノイズを毎回変えると試行が再現できない → 回ごとに GOLDEN=g の定数ノイズ = 回ごとに違う・決定的な試行。
成功(非衝突)はそのまま手本(r3gen/<name>_g<g>_i0。r3_select_demos が採点の条件・成功・非衝突・300 step 未満で拾う)。
回ごとに、まだ成功の無い課題だけを回す。サーバは評価レーンと同じ(policy_server.py そのまま、vendor・hf_cache は finals_pi)。
  usage: r3_pi_bon.py --ckpt <π の重み> --tasks-file <穴の一覧> --name pibon --passes 8 [--g0 1] [--par 3] [--port0 8480]
  ★ 置き場の名前に "90" を入れない(r3_select_demos が L90 として飛ばす)
"""
import argparse
import glob
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--tasks-file", required=True)
ap.add_argument("--name", required=True); ap.add_argument("--passes", type=int, default=8)
ap.add_argument("--g0", type=int, default=1); ap.add_argument("--par", type=int, default=3)
ap.add_argument("--port0", type=int, default=8480)
a = ap.parse_args()
assert "90" not in a.name
HOME = os.path.expanduser("~"); P = Path(HOME) / "data/parc"; KIT = Path("/work/kit"); LP = "/work/LIBERO-plus"
PY = f"{HOME}/venv_pi/bin/python"; W = Path("/work/pibon") / a.name; W.mkdir(parents=True, exist_ok=True)
tasks = [l.strip() for l in open(a.tasks_file) if l.strip()]


def ok_tasks(d):
    s = set()
    for f in glob.glob(str(d) + "/*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        if e.get("success") and not e.get("collided") and int(e.get("steps") or 999) < 300:
            s.add(m["task_id"])
    return s


def up(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); return True
    except Exception:
        return False


solved = set()
for g in range(a.g0, a.g0 + a.passes):
    od = P / "r3gen" / f"{a.name}_g{g}_i0"
    solved |= ok_tasks(od)   # やり直しのときは既にある分を数える
    todo = [t for t in tasks if t not in solved]
    if not todo:
        break
    od.mkdir(parents=True, exist_ok=True)
    srvs, cls = [], []
    for k in range(a.par):
        sd = W / f"srv_{k}"; shutil.rmtree(sd, ignore_errors=True); (sd / "model_weights").mkdir(parents=True)
        shutil.copy2(KIT / "finals_pi/policy_server.py", sd / "policy_server.py")
        os.symlink(KIT / "finals_pi/vendor", sd / "vendor")
        os.symlink(a.ckpt, sd / "model_weights/policy")
        os.symlink(KIT / "finals_pi/model_weights/hf_cache", sd / "model_weights/hf_cache")
        env = {k_: v for k_, v in os.environ.items() if not k_.startswith(("PARC_", "HF_", "MUJOCO_", "PYOPENGL_")) and k_ != "PYTHONPATH"}
        env["PARC_GOLDEN"] = str(g)
        srvs.append(subprocess.Popen([PY, str(sd / "policy_server.py"), "--port", str(a.port0 + k)], cwd=sd, env=env,
                                     stdout=open(W / f"srv_g{g}_{k}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
    t0 = time.time()
    for k in range(a.par):
        for _ in range(240):
            if up(a.port0 + k) or "Traceback" in (W / f"srv_g{g}_{k}.log").read_text(errors="replace"):
                break
            time.sleep(5)
        mine = todo[k::a.par]
        if not mine:
            continue
        sh = W / f"shard_g{g}_{k}.txt"; sh.write_text("\n".join(mine) + "\n")
        env = dict(os.environ)
        for k_ in [x for x in env if x.startswith(("PARC_OBS_SIGMA", "PARC_RTC", "PARC_EMA", "PARC_BLEND", "PARC_GOLDEN"))]:
            env.pop(k_)
        env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0", PYTHONPATH=f"{LP}:{KIT}", PARC_LIBERO=LP,
                   MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PARC_EVAL="1", PARC_POLICY_URL=f"http://127.0.0.1:{a.port0 + k}",
                   PARC_POLICY_PROTO="official", PARC_SEED0="42", PARC_INIT_OFF="0", PARC_TASKS_LENIENT="1",
                   PARC_TC=str(KIT / "work/evalcfg/tc.json"), PARC_TASKS=str(sh), PARC_OUT=str(od), PARC_MODEL_PATH=a.ckpt,
                   PARC_T1_TASKS_CSV=str(W / f"t1csv_g{g}_{k}.csv"), PARC_REC_JOINT="1")
        cls.append(subprocess.Popen([PY, str(KIT / "work/collect_dpo.py"), "1", str(len(mine))], cwd=KIT, env=env,
                                    stdout=open(W / f"col_g{g}_{k}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
    for c in cls:
        c.wait()
    for s in srvs:
        s.terminate()
        try:
            s.wait(30)
        except Exception:
            s.kill()
    new = ok_tasks(od) - solved
    solved |= new
    print(f"{time.strftime('%H:%M')} 回 g={g}: {len(todo)} 課題を試して 成功 {len(new)}・累計 {len(solved)}/{len(tasks)}"
          f"({(time.time() - t0) / 60:.0f} 分)→ {od.name}", flush=True)
print(f"PIBON_DONE {a.name}: {len(solved)}/{len(tasks)}", flush=True)
(W / "solved.txt").write_text("\n".join(sorted(solved)) + "\n")
