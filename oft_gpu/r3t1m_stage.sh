#!/bin/bash
# ★ 10/30 同じ box(24h のセッション)で、T2 のデータ作りが終わったら r3t1m を起こす。記録 records/2026-10-30/r3x.md。
#   setsid nohup bash ~/r3x/r3t1m_stage.sh >> ~/r3x/t1m_stage.log 2>&1 < /dev/null &
P=$HOME/data/parc; PY=/home/katsuki-ono/venv_parc/bin/python
cnt() { local n; n=$(grep -c R3DG_DONE $P/r3dg.log 2>/dev/null); echo "${n:-0}"; }   # ★ grep -c は 0 件でも 0 を出して終了コード 1(|| echo 0 だと 0 が 2 つ)
n0=$(cnt)
echo "$(date '+%H:%M:%S UTC') データ作りの終わり(R3DG_DONE が $n0 → 増える)を待つ"
until [ "$(cnt)" -gt "$n0" ]; do sleep 120; done
echo "$(date '+%H:%M:%S UTC') データ作りが終わった"
for p in /proc/[0-9]*; do a=$(tr '\0' ' ' < $p/cmdline 2>/dev/null); case "$a" in *r3_datagen[.]sh*|*dg_te_server*) echo "★ まだ残っている: ${p#/proc/} ${a:0:80}";; esac; done
# 先生の T1 の出力(1 周目・2 周目)を通しの手本に(同じ名前は上書き = 同じ中身)→ 穴を数え直す
for d in $P/r3gen/tchr_t1 $P/r3gen/tchr_t1b; do [ -d $d ] && $PY ~/r3x/r3_build_fill.py $d $P/r3gen/dgte_i0 $P/r3gen/tfill_i0; done
$PY ~/r3x/r3_holes.py /work/kit/work/evalcfg/tc.json $P --gens dgte_i0 tfill_i0 | tail -14
$PY ~/r3x/r3t1m_select.py /work/kit/work/evalcfg/tc.json $P
cp ~/r3x/make_mix.py ~/r3x/r3_pi.sh ~/r3x/launch_r3t1m.sh /work/kit/oft_gpu/
( flock -w 900 9; parc-home-sync data-push > ~/r3x/push2.log 2>&1; echo "push rc=$?" ) 9>/work/.push.lock
bash /work/kit/oft_gpu/launch_r3t1m.sh
echo "R3T1M_STAGE_DONE $(date '+%H:%M:%S UTC')"
