#!/bin/bash
# 10/31 網羅の押し込み(ユーザーの指示)。records/2026-10-30/r3x.md。r3t2m の学習はこの後(足した課題も最初から同じ密度で覚えさせる)
# 0) kit に r3x の最新を重ねる 1) 穴を数え直す 2) CPU: *_moved の起動・解けない基タスクの静止の時刻・最高速の先生(48〜60 step の窓)
# 3) GPU: π の準備 → π ベースで穴を 5 回(GOLDEN 1〜5)→ r3t1m 96k で 3 回 4) 数え直し
set -uo pipefail
P=$HOME/data/parc; PYP=$HOME/venv_parc/bin/python; PYI=$HOME/venv_pi/bin/python; K=/work/kit; X=$HOME/r3x
until grep -q R3_BOOT2_DONE ~/r3_boot2.log 2>/dev/null; do grep -q '★ 段で失敗' ~/r3_boot2.log && { echo "★ boot2 失敗"; exit 1; }; sleep 20; done
cp $X/collect_dpo_latest.py $K/work/collect_dpo.py
cp $X/teacher/*.py $X/kitov/pp_direct.py $X/kitov/moka_direct.py $X/pp_fast.py $K/work/teacher/
cp $X/kitov/rh_official.py $K/work/rh_official.py
mkdir -p $K/work/diag && cp $X/kitov/rest_drift.py $X/kitov/r3cov.py $X/moved_load.py $K/work/diag/
cp $X/make_mix.py $X/r3_pi.sh $X/launch_r3pi.sh $X/r3_select_demos.py $K/oft_gpu/
grep -q PARC_REPLAY $K/work/collect_dpo.py && echo "kit: collect_dpo は最新(PARC_REPLAY あり)"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MUJOCO_EGL_DEVICE_ID=0 PYTHONPATH=/work/LIBERO-plus:/work/kit PARC_LIBERO=/work/LIBERO-plus MPLBACKEND=Agg PYTHONUNBUFFERED=1
cd /work
echo "== 1) 穴 $(date -u +%H:%M)"
$PYP $K/work/diag/r3cov.py > $X/cov_before.txt 2>&1; head -50 $X/cov_before.txt
echo "== 2) CPU $(date -u +%H:%M)"
for i in 0 1; do nice -n 5 $PYP $K/work/diag/moved_load.py --out $X/moved_load.jsonl --shard $i/2 > $X/moved_$i.log 2>&1 & done
$PYP - <<'PY'
import json, sys
sys.path[:0] = ['/work/kit/work/teacher', '/work/kit', '/work/kit/work']
from tv1_common import stem_for, UNSOLV
cat = {r['name']: r['category'] for rows in json.load(open('/work/kit/work/evalcfg/tc.json')).values() for r in rows}
xs = sorted(t for t in cat if stem_for(t) in UNSOLV)
open('/home/katsuki-ono/r3x/unsolv_tasks.txt', 'w').write('\n'.join(xs) + '\n')
print('解けない基タスクの課題(T1・T2)', len(xs))
rs = [json.loads(l) for l in open('/home/katsuki-ono/r3x/rest_T2.jsonl')]
w = [r['task_id'] for r in rs if r.get('max_mm', 0) > 1.0 and (r.get('first_1mm_step') or 0) >= 40]
open('/home/katsuki-ono/r3x/window_tasks.txt', 'w').write('\n'.join(w) + '\n')
print('静止で 40 step 以降に動く(最高速の先生で狙う)', len(w))
PY
for i in 0 1 2 3; do nice -n 5 $PYP $K/work/diag/rest_drift.py --tasks-file $X/unsolv_tasks.txt --out $X/rest_unsolv.jsonl --shard $i/4 > $X/rest_u_$i.log 2>&1 & done
for i in 0 1; do nice -n 5 $PYP $K/work/teacher/pp_fast.py --tasks-file $X/window_tasks.txt --out $P/r3gen/ppf_i0 --shard $i/2 > $X/ppf_$i.log 2>&1 & done
echo "== 3) GPU $(date -u +%H:%M)"
bash $X/pi_prep.sh > $X/pi_prep.log 2>&1 || { echo "★ π の準備に失敗"; tail -5 $X/pi_prep.log; }
tail -3 $X/pi_prep.log
comm -12 <(sort $P/r3holes_T2_restok.txt) <(sort $P/r3holes_T2_now.txt) > $X/bon_tasks.txt
echo "π で試す穴 $(wc -l < $X/bon_tasks.txt)"
$PYI $X/r3_pi_bon.py --ckpt /work/kit/finals_pi/model_weights/policy --tasks-file $X/bon_tasks.txt --name pibonb --passes 5 --par 4 > $X/pibonb.log 2>&1
tail -6 $X/pibonb.log
$PYI $X/r3_pi_bon.py --ckpt /work/pi/runs/pi_r3t1m/ckpt_96000 --tasks-file $X/bon_tasks.txt --name pibont --passes 3 --par 4 > $X/pibont.log 2>&1
tail -4 $X/pibont.log
wait
echo "== 4) 数え直し $(date -u +%H:%M)"
$PYP $K/work/diag/r3cov.py > $X/cov_after.txt 2>&1; head -50 $X/cov_after.txt
( flock -w 900 9; parc-home-sync data-push > $X/push_cov.log 2>&1; echo "push rc=$?" ) 9>/work/.push.lock
echo "COV_PUSH_DONE $(date -u +%H:%M)"
