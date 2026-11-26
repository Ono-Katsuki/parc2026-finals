#!/bin/zsh
# ★ 11/12 s5: perc7_train(near8・dref7)の後に、(1) 遠くの補正器を o の規則の結果で選ぶ(dref7 が near8 単独を 1 本でも下回れば dref6 のまま)、
#   (2) 置き場所の留め(PLACE_CLIP)を緩めたら本が置けるかを o の規則で見る(pc)、(3) 頭 t2 + 旗 X を u40 / gtrh / o で測り直す(前: 19 / 60 / 10)。出力 work/t3lite/s5.out、終わりの印 S5_DONE
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini26; F=$HOME/dev/PARC2026_final/compe/t3/assets; setopt null_glob
until grep -qE "PERC7_TRAIN_DONE|停止" $S/perc7_train.out 2>/dev/null; do sleep 30; done
grep -q PERC7_TRAIN_DONE $S/perc7_train.out || { echo "perc7_train が止まっている → 停止"; exit 1; }
while [ -f $L ]; do sleep 30; done; echo "s5 $$" > $L; fail() { echo "$(date '+%H:%M') 停止: $1"; rm -f $L; exit 1; }
n8=$(grep "^o\[n8\]" $S/perc7_train.out | sed 's/.*成功 \([0-9]*\).*/\1/'); d7=$(grep "^o\[d7n8\]" $S/perc7_train.out | sed 's/.*成功 \([0-9]*\).*/\1/')
if [ "$d7" -ge "$n8" ]; then R=$S/refd/dref7.pt; else R=$S/refd/dref6.pt; fi; N=$S/refd/near8.pt; echo "o の規則: near8 単独 $n8・dref7+near8 $d7 → 補正器 $R $N"; echo "$R $N" > $D/refiners.txt
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
H=$S/mini25/head_t2.pt
sm() {   # 札 物差し
  [ "$(cat $D/$1_$2_?.log | grep -c EVAL_DONE)" = 3 ] || fail "評価 $1 $2"
  $PY - $D/$1_$2 $1 $2 <<'PYEOF'
import json, glob, sys, time
R = sum((json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "_?.json"))), []); S = [r for r in R if r["success"]]; md = lambda k: sorted(r.get(k, 0) for r in S)[len(S) // 2] if S else "-"
print(time.strftime("%H:%M"), sys.argv[2], sys.argv[3] + ": 成功", len(S), "/", len(R), "ep0", sum(r["ep"] == 0 for r in S), "持ち上げ", sum(r["lift"] > .03 for r in R), "衝突", sum(bool(r["collided"]) for r in R), "| 成功本の中央 step", md("steps"), "jerk", md("jerk"), "| 課題別 " + " ".join("%s %d/%d" % (t[9:20], sum(r["success"] for r in R if r["task"] == t), sum(r["task"] == t for r in R)) for t in sorted({r["task"] for r in R})) if sys.argv[3] == "o" else "", flush=True)
PYEOF
}
evo() {   # 札 頭 → 公式 3 課題 × init 0〜9
  local P=(); for k in 0 1 2; do EVAL_EPS=10 caffeinate -i $PY $S/mini4.py eval --ref $R --head $2 --list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $S/ground_off4.json --shard $k/3 --out $D/$1_o_$k.json > $D/$1_o_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done; sm $1 o; }
PLACE_CLIP=.3 RULE4=1 evo pc $H
evo t2 $H
P=(); for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H --qwen-json $S/ground811_u40.json --shard $k/3 --out $D/t2_u_$k.json > $D/t2_u_$k.log 2>&1 < /dev/null & P+=($!); done
for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground_gtrh.json --shard $k/3 --out $D/t2_g_$k.json > $D/t2_g_$k.log 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done; sm t2 u; sm t2 g
rm -f $L; echo S5_DONE
