#!/bin/bash
# ★ 10/30 15:5x 手本集めを平均化 OFT(毎 step 推論、1 時間 約 350 本)から R1+gvSS(8 step ごと + GROOVE、提出中の T1 と同じ版)に切り替える。
#   ユーザーの指示→ 推論が 1/8 で、成功率も平均化より高い(手元 80 課題で平均化は 失 7・得 2)。記録 records/2026-10-30/r3x.md。
#   setsid nohup bash ~/r3x/r3gv_switch.sh >> ~/r3x/gv_switch.log 2>&1 < /dev/null &
# 順: (1) 先生の T1 の 2 周目を通しの手本へ → 穴を数え直す (2) 課題の一覧 A = T1 の穴 → T2 の未収集 → T2 の平均化の失敗(先生の穴埋めと重なりうる → 覚えさせる前に 1 課題 1 本に)
#     (3) 平均化のデータ作りを PID で止める (4) gvSS で A(出力 dggv_i0)→ LIBERO-90 の変種 B(tc_l90.json、出力 dggv90_i0)
#     (5) 終わったら r3dg.log に R3DG_DONE を書く(r3t1m_stage.sh の合図。止める時刻は今までと同じ 起動 + 11h25m)
set -uo pipefail
P=$HOME/data/parc; KIT=/work/kit; PY=$HOME/venv_parc/bin/python; ST=$P/stamps
say() { echo "$(date '+%m/%d %H:%M:%S') $*"; }
T0=$(( $(date +%s) - $(ps -o etimes= -p 1 | tr -d ' ') )); END=$(( T0 + 11 * 3600 + 1500 ))
say "止める時刻 $(date -d @$END '+%H:%M UTC')"
# (1)
$PY ~/r3x/r3_build_fill.py $P/r3gen/tchr_t1b $P/r3gen/dgte_i0 $P/r3gen/tfill_i0
$PY ~/r3x/r3_holes.py $KIT/work/evalcfg/tc.json $P --gens dgte_i0 tfill_i0 | tail -12
# (2)
$PY - "$KIT/work/evalcfg/tc.json" "$P" <<'PY'
import json, sys, glob
from pathlib import Path
tc = json.load(open(sys.argv[1])); P = Path(sys.argv[2])
cat = {r["name"]: r["category"] for rows in tc.values() for r in rows}
T2 = ("Robot Initial States", "Sensor Noise", "Camera Viewpoints", "Objects Layout")
tried = set(); ok = set()
for g in ("dgte_i0", "tfill_i0"):
    for f in glob.glob(str(P / "r3gen" / g / "*.npz")):
        import numpy as np
        try:
            m = json.loads(str(np.load(f, allow_pickle=True)["meta"]))
        except Exception:
            continue
        t = m["task_id"]; tried.add(t); e = m["episodes"][0]
        if e.get("success") and not e.get("collided"):
            ok.add(t)
h1 = [l.strip() for l in open(P / "r3holes_T1.txt") if l.strip()]
untried = sorted(t for t, c in cat.items() if c in T2 and t not in tried)
fail2 = sorted(t for t, c in cat.items() if c in T2 and t in tried and t not in ok)
A = h1 + untried + fail2
(P / "r3gv_A.txt").write_text("\n".join(A) + "\n")
print(f"一覧 A: T1 の穴 {len(h1)} → T2 の未収集 {len(untried)} → T2 の失敗 {len(fail2)} = {len(A)}", flush=True)
PY
# (3) 平均化のデータ作り(r3_datagen.sh)を止める。★ 自分の引数に同じ文字列が載らないよう、ps の出力を python で絞って PID を取る
pg=$($PY - <<'PY'
import subprocess
out = subprocess.run(["ps", "-eo", "pid=,pgid=,args="], capture_output=True, text=True).stdout
g = sorted({l.split()[1] for l in out.splitlines() if "oft_gpu/r3_datagen.sh" in l and "r3_datagen_k" not in l})
print(" ".join(g))
PY
)
say "平均化のデータ作りの pgid: ${pg:-なし}"
for g in $pg; do kill -TERM -- -$g 2>/dev/null && say "止めた: pgid $g"; done
for _ in $(seq 1 36); do
  sleep 5
  n=$($PY -c "import subprocess; o=subprocess.run(['ps','-eo','args='],capture_output=True,text=True).stdout; print(sum(1 for l in o.splitlines() if 'dg_te_server' in l or ('collect_dpo.py' in l and 'r3gen/dgte_i0' in l) or 'srv_' in l and 'policy_server.py' in l and '/work/dg/' in l))")
  [ "$n" = 0 ] && break
done
say "残りのサーバ・収集器: $n"
cp ~/r3x/r3_datagen_k.sh $KIT/oft_gpu/r3_datagen_k.sh
mkdir -p $KIT/finals_gvss && cp ~/r3x/finals_gvss_policy_server.py $KIT/finals_gvss/policy_server.py
# (4)
run() {  # run <出力名> <一覧> <課題表>
  ( export DG_GEN=$1 DG_SERVER=$KIT/finals_gvss/policy_server.py DG_TASKS=$2 DG_TC=$3 DG_PASSES=0 DG_MODEL_ID=r1_f5rep27k_gvss DG_END_BY=$END DG_PUSH_MIN=30
    cd /work && bash $KIT/oft_gpu/r3_datagen_k.sh )
}
say "A: gvSS で $(grep -c . $P/r3gv_A.txt) 課題 → r3gen/dggv_i0"
run dggv $P/r3gv_A.txt $KIT/work/evalcfg/tc.json >> $P/r3dg_gv.log 2>&1
grep -E '##########' $P/r3dg_gv.log | tail -2
if [ "$(date +%s)" -lt $(( END - 1800 )) ]; then
  $PY -c "import json; t=json.load(open('$KIT/work/evalcfg/tc_l90.json')); open('$P/r3gv_B.txt','w').write('\n'.join(r['name'] for rows in t.values() for r in rows)+'\n')"
  say "B: LIBERO-90 の変種 $(grep -c . $P/r3gv_B.txt) 課題 → r3gen/dggv90_i0"
  run dggv90 $P/r3gv_B.txt $KIT/work/evalcfg/tc_l90.json >> $P/r3dg_gv.log 2>&1
  grep -E '##########' $P/r3dg_gv.log | tail -2
fi
( flock -w 900 9; parc-home-sync data-push > ~/r3x/push_gv.log 2>&1; echo "push rc=$?" ) 9>/work/.push.lock
echo "########## $(date '+%m/%d %H:%M') r3dg: R3DG_DONE(gvSS に切り替えた後の A・B が済んだ)##########" >> $P/r3dg.log
say "R3GV_SWITCH_DONE"
