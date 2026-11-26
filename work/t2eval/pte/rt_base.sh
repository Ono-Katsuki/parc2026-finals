#!/bin/zsh
# ★ 11/17 夜 落ちた本を「作り直さずに」再生(--pre 999 = 全部そのまま残す)。再生そのものの合格率 = 先生の上限。印 RT_BASE_DONE
cd ~/dev/PARC2026_pre || exit 1; R=work/t2eval/pte/rt
./venv/bin/python - <<'PY'
import numpy as np, json, glob, os, shutil
R = "work/t2eval/pte/rt/"; os.makedirs(R + "t2all_f2", exist_ok=True)
ok = set()
for f in glob.glob(R + "t2all2/out/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); e = m["episodes"][0]
    if e["success"] and not e["collided"]: ok.add(m["task_id"])
n = 0
for f in glob.glob(R + "t2all2/src/*.npz"):
    m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    if m["task_id"] not in ok: shutil.copy(R + "t2all_f/" + m["retime_of"], R + "t2all_f2/"); n += 1
print("2 回とも落ち", n)
PY
./venv/bin/python work/t2eval/pte/retime.py t2base $R/t2all_f2 --pre 999 --post 999 | tail -2
work/t2eval/pte/rt_replay.sh t2base
./venv/bin/python work/t2eval/pte/terms3.py そのまま=$R/t2base/out | tail -1
echo "$(date +%H:%M) RT_BASE_DONE"
