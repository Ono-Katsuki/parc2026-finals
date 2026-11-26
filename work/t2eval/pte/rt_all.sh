#!/bin/zsh
# ★ 11/17 夜 継ぎ目合わせ版の先生を T2 memG の成功全部で確かめる(CPU だけ・sim 1 本)。落ちた本は緩い作り直し(折れ線 1cm・丸め σ2)でもう一度。印 RT_ALL_DONE
cd ~/dev/PARC2026_pre || exit 1; R=work/t2eval/pte/rt; S=work/t2eval/res_r3t2m4c41000
./venv/bin/python work/t2eval/pte/retime.py t2all $S | tail -2
work/t2eval/pte/rt_replay.sh t2all
./venv/bin/python - <<'PY'
import numpy as np, json, glob, os, shutil
R = "work/t2eval/pte/rt/"; os.makedirs(R + "t2all_f", exist_ok=True)
ok = set()
for f in glob.glob(R + "t2all/out/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); e = m["episodes"][0]
    if e["success"] and not e["collided"]: ok.add(m["task_id"])
n = 0
for f in glob.glob(R + "t2all/src/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    if m["task_id"] not in ok:
        shutil.copy("work/t2eval/res_r3t2m4c41000/" + m["retime_of"], R + "t2all_f/"); n += 1
print("1 回目 成功", len(ok), "落ち", n)
PY
./venv/bin/python work/t2eval/pte/retime.py t2all2 $R/t2all_f --eps 0.01 --round 2 | tail -2
work/t2eval/pte/rt_replay.sh t2all2
./venv/bin/python work/t2eval/pte/terms3.py 元=$S 一回目=$R/t2all/out 二回目=$R/t2all2/out | tail -4
echo "$(date +%H:%M) RT_ALL_DONE"
