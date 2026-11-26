#!/usr/bin/env python3
"""★ 10/31 採点と同じ「環境変数なし」で π サーバの既定の出し方を確かめる(r3t1m の T1 置き換えの前に)。records/2026-10-30/r3x.md。
採点は env を渡さない(parc2026-grader-passes-no-env: 配線ミス 3 回)。評価レーンの memG・memR はサーバに PARC_GOLDEN=0・PARC_RTC=1 を
env で渡して測っている → 提出ではサーバの既定を書き換える。その書き換えた版を PARC_*・HF_*・PYTHONPATH・MUJOCO_* を外したサーバで、
評価レーンと同じ課題・init 0・seed 42 に通し、評価レーンの結果(results/r3_<名前>_mem{E,G,R})と課題ごとに
成否・衝突・step・行動列のビット一致を照合する。サーバは /reset の seed で乱数を初期化するので、課題の順番や分け方が違っても
同じ課題なら行動列は一致するはず(parc2026-local-eval-is-deterministic)。
あわせてサーバが起動後に出した行(採点ログも審査対象 = 出してよいのは起動時の構成情報だけ、parc2026-submission-output-rules)を数える。
  usage: r3_envfree_check.py --ckpt /work/pi/runs/pi_r3t1m/ckpt_96000 --name r3t1mc96000 [--modes E,G,R] [--n 60] [--par 3] [--port0 8490]
         評価レーンの結果が後から揃ったら --compare-only で照合だけ
"""
import argparse
import collections
import glob
import json
import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True); ap.add_argument("--name", required=True)
ap.add_argument("--tag", default="r3t1m"); ap.add_argument("--modes", default="E,G,R")
ap.add_argument("--n", type=int, default=60); ap.add_argument("--par", type=int, default=3)
ap.add_argument("--port0", type=int, default=8490); ap.add_argument("--out", default="/work/envfree")
ap.add_argument("--compare-only", action="store_true")
ap.add_argument("--srv-root", default="", help="展開した提出物(pack_t1_pi.py の出力)をそのまま起動する(既定の書き換えはしない。--modes は照合する物差しの 1 文字)")
a = ap.parse_args()

HOME = os.path.expanduser("~"); P = Path(HOME) / "data/parc"; KIT = Path("/work/kit"); LP = "/work/LIBERO-plus"
PY = f"{HOME}/venv_pi/bin/python"; OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
# 提出で書き換える既定(E は書き換えない)
PATCH = {"E": None,
         "G": ('GOLDEN = os.environ.get("PARC_GOLDEN", "")', 'GOLDEN = os.environ.get("PARC_GOLDEN", "0")'),
         "R": ('RTC_ON = os.environ.get("PARC_RTC", "") == "1"', 'RTC_ON = os.environ.get("PARC_RTC", "1") == "1"')}
tasks = [l.strip() for l in open(P / f"{a.tag}_memE.txt") if l.strip()][:a.n]
modes = [m for m in a.modes.split(",") if m]


def bare_env():
    """採点に近い env: 評価レーンが足す PARC_*・HF_*・MUJOCO_*・PYOPENGL_*・PYTHONPATH を外す"""
    return {k: v for k, v in os.environ.items()
            if not k.startswith(("PARC_", "HF_", "MUJOCO_", "PYOPENGL_")) and k != "PYTHONPATH"}


def up(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3); return True
    except Exception:
        return False


def run_mode(m):
    od = OUT / f"res_{a.name}_{m}"; shutil.rmtree(od, ignore_errors=True); od.mkdir(parents=True)
    srvs, cls, ready_at = [], [], {}
    for k in range(a.par):
        if a.srv_root:
            sd = Path(a.srv_root)
        else:
            sd = OUT / f"srv_{m}_{k}"; shutil.rmtree(sd, ignore_errors=True); (sd / "model_weights").mkdir(parents=True)
            src = (KIT / "finals_pi/policy_server.py").read_text()
            if PATCH[m]:
                old, new = PATCH[m]
                assert src.count(old) == 1, f"{m}: 書き換える既定の行が 1 か所でない"
                src = src.replace(old, new)
            (sd / "policy_server.py").write_text(src)
            os.symlink(KIT / "finals_pi/vendor", sd / "vendor")
            os.symlink(a.ckpt, sd / "model_weights/policy")
            os.symlink(KIT / "finals_pi/model_weights/hf_cache", sd / "model_weights/hf_cache")
        srvs.append(subprocess.Popen([PY, str(sd / "policy_server.py"), "--port", str(a.port0 + k)], cwd=sd, env=bare_env(),
                                     stdout=open(OUT / f"srv_{m}_{k}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
    for k in range(a.par):
        for _ in range(240):
            if up(a.port0 + k) or "Traceback" in (OUT / f"srv_{m}_{k}.log").read_text(errors="replace"):
                break
            time.sleep(5)
        ready_at[k] = len((OUT / f"srv_{m}_{k}.log").read_text(errors="replace").splitlines())
        sh = OUT / f"shard_{m}_{k}.txt"; sh.write_text("\n".join(tasks[k::a.par]) + "\n")
        env = bare_env()
        env.update(MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", MUJOCO_EGL_DEVICE_ID="0", PYTHONPATH=f"{LP}:{KIT}", PARC_LIBERO=LP,
                   MPLBACKEND="Agg", PYTHONUNBUFFERED="1", PARC_EVAL="1", PARC_POLICY_URL=f"http://127.0.0.1:{a.port0 + k}",
                   PARC_POLICY_PROTO="official", PARC_SEED0="42", PARC_INIT_OFF="0", PARC_TASKS_LENIENT="1",
                   PARC_TC=str(KIT / "work/evalcfg/tc.json"), PARC_TASKS=str(sh), PARC_OUT=str(od), PARC_MODEL_PATH=a.ckpt,
                   PARC_T1_TASKS_CSV=str(OUT / f"t1csv_{m}_{k}.csv"), PARC_REC_JOINT="1")
        cls.append(subprocess.Popen([PY, str(KIT / "work/collect_dpo.py"), "1", str(len(tasks[k::a.par]))], cwd=KIT, env=env,
                                    stdout=open(OUT / f"col_{m}_{k}.log", "w"), stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL))
    for c in cls:
        c.wait()
    for s in srvs:
        s.terminate()
        try:
            s.wait(30)
        except Exception:
            s.kill()
    # サーバの出力: 起動まで(構成情報)と起動後(採点ログに 1 エピソードごとに残る行)
    head, after = collections.Counter(), collections.Counter()
    for k in range(a.par):
        L = (OUT / f"srv_{m}_{k}.log").read_text(errors="replace").splitlines()
        for i, l in enumerate(L):
            key = re.sub(r"[0-9.]+", "#", l.strip())[:70]
            if key and "GET /health" not in key and "POST /" not in key:
                (head if i < ready_at[k] else after)[key] += 1
    print(f"== {m}: 結果 {len(glob.glob(str(od) + '/*.npz'))}/{len(tasks)} 課題")
    print("   起動までの行:", dict(head.most_common(8)))
    print("   起動後の行:", dict(after.most_common(8)))


def load_dir(d):
    out = {}
    for f in glob.glob(str(d) + "/*.npz"):
        try:
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); e = m["episodes"][0]
        except Exception:
            continue
        out[m["task_id"]] = (bool(e.get("success")), bool(e.get("collided")), int(e.get("steps") or 0), np.asarray(z["action_0"]))
    return out


if not a.compare_only:
    for m in modes:
        run_mode(m)
for m in modes:
    ld = P / "results" / f"r3_{a.name}_mem{m}"
    if not (ld / "DONE").exists():
        print(f"{m}: 評価レーンの {ld.name} がまだ無い → 後で --compare-only"); continue
    mine, lane = load_dir(OUT / f"res_{a.name}_{m}"), load_dir(ld)
    ts = [t for t in tasks if t in mine and t in lane]
    res = sum(mine[t][:3] == lane[t][:3] for t in ts)
    bit = sum(mine[t][3].shape == lane[t][3].shape and np.array_equal(mine[t][3], lane[t][3]) for t in ts)
    ok_m = sum(mine[t][0] and not mine[t][1] for t in ts); ok_l = sum(lane[t][0] and not lane[t][1] for t in ts)
    print(f"{m}: 照合 {len(ts)}/{len(tasks)} 課題・成否/衝突/step 一致 {res}・行動列ビット一致 {bit}・成功 env なし {ok_m} / 評価レーン {ok_l}")
    for t in ts:
        if mine[t][:3] != lane[t][:3]:
            print(f"   違い {t[:60]}: env なし {mine[t][:3]} / レーン {lane[t][:3]}")
