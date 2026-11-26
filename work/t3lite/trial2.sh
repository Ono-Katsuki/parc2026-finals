#!/bin/zsh
# ★ 11/03 t3lite の試しを 1 本: (特徴が無ければ抽出) → 学習 → u40(学習外 40 課題 × 2)→ cond3(40)。結果は work/t3lite/trials.tsv に 1 行。
#   ユーザーの指示→ 1 本 約 20 分で回す。
#   ★ u40 は選ぶのに何度も使う物差し → 選んだ版は最後に別の物差し(cond3・別 seed)でも確かめる。
#   usage: zsh work/t3lite/trial2.sh <tag> <feats> "<feats 引数>" "<train 引数>" ["<serve 引数>" <頭の tag(学習済みを使い回す)>]
set -uo pipefail
cd ~/dev/PARC2026_pre
tag=$1; FE=$2; FARGS=$3; TARGS=$4; SARGS=${5:-}; HT=${6:-$1}
L=work/t3lite; O=$L/out; PY=./venv/bin/python; PORT=8674; FIX=work/evalcfg/r3_instr_fix.json; T=$L/tr_$tag; mkdir -p $T
say() { echo "$(date -u '+%m/%d %H:%M:%S') trial[$tag]: $*"; }
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1
if [ ! -s $O/$FE ]; then
  say "特徴 $FE"
  eval $PY oft_gpu/t3lite.py feats --out $O --feats $FE --mix $L/mix --groups t3grid,t3r2,t3lang --stride 3 --workers 4 --img-size 126 --instr-fix $FIX $FARGS > $T/feats.log 2>&1 \
    || { say "★ 特徴に失敗"; tail -5 $T/feats.log; exit 1; }
fi
if [ ! -f $O/head_$HT.pt ]; then
  say "学習"
  eval $PY oft_gpu/t3lite.py train --out $O --feats $FE --head head_$HT.pt $TARGS > $T/train.log 2>&1 || { say "★ 学習に失敗"; tail -5 $T/train.log; exit 1; }
  grep 'epoch' $T/train.log | tail -1
fi
$PY oft_gpu/t3lite.py serve --out $O --head head_$HT.pt --port $PORT --instr-fix $FIX $=SARGS > $T/srv.log 2>&1 &
SP=$!
for i in $(seq 1 120); do curl -s -o /dev/null http://127.0.0.1:$PORT/health && break; grep -q Traceback $T/srv.log && break; sleep 5; done
curl -s -o /dev/null http://127.0.0.1:$PORT/health || { say "★ サーバが起動しない"; tail -5 $T/srv.log; kill $SP 2>/dev/null; exit 1; }
[ -s $T/u40.json ] || { say "u40"; $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 \
      --bddl-dir work/t3_u55 --episodes 2 --init-dir work/t3_u55_init --out $T/u40.json > $T/eval_u40.log 2>&1; }
[ -s $T/cond3.json ] || { say "cond3"; $PY work/eval_t3_policy.py --meta work/t3_train/BENCH.json --server-url http://127.0.0.1:$PORT --max-steps 300 --limit 0 \
      --bddl-dir work/t3_cond3 --episodes 1 --cond-hard --cond-seed 951 --init-dir work/t3_cond3_init --out $T/cond3.json > $T/eval_cond3.log 2>&1; }
kill $SP 2>/dev/null; wait $SP 2>/dev/null
$PY - $tag $T work/evalcfg/t3_u40_nodemo.txt "$FE $FARGS | $TARGS | serve $SARGS head $HT" <<'PYS' | tee -a $L/trials.tsv
import json, sys
tag, T, ndp, desc = sys.argv[1:5]
nd = {l.strip() for l in open(ndp) if l.strip()}
def st(xs):
    ok = sum(1 for x in xs if x.get("done") and not x.get("collided")); lift = sum(1 for x in xs if (x.get("obj_lift_max") or 0) >= 0.03)
    ee = sorted(x.get("ee_to_obj_min", 9) for x in xs) or [9]
    return f"{ok}/{len(xs)}", lift, f"{ee[len(ee)//2]*100:.1f}", sum(1 for x in xs if x.get("collided"))
u = json.load(open(f"{T}/u40.json")); c = json.load(open(f"{T}/cond3.json"))
a = st(u); n = st([x for x in u if any(k in x.get("task", "") for k in nd)]); cc = st(c)
print("\t".join(map(str, [tag, "u40", *a, "nodemo", *n, "cond3", *cc, desc])))
PYS
say "TRIAL_DONE"
