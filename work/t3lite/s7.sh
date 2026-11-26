#!/bin/zsh
# ★ 11/12 s7: 頭を公式の作りの init で DAgger。s5 で頭 t2 は公式 3 課題 17/30(規則 19)・スープ 7/10(規則 9)で ep0 を落とす → 公式 3 課題 × 公式 init 10〜49(0〜9 は物差しのまま)を
#   頭 t2 + 先生の混ぜ運転で 3 種(360 本)集め、これまでのデータに足して頭 t3。物差し: o(Qwen 旧 / s6 の新)・u40・gtrh を頭 t2(s5)と比べる。出力 work/t3lite/s7.out、終わりの印 S7_DONE
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini26; D0=$S/mini25; F=$HOME/dev/PARC2026_final/compe/t3/assets; setopt null_glob
until grep -qE "S6_DONE|停止" $S/s6.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "s7 $$" > $L; fail() { echo "$(date '+%H:%M') 停止: $1"; rm -f $L; exit 1; }
[ -f $D/refiners.txt ] || fail "補正器の選択が無い"; set -- $(cat $D/refiners.txt); R=$1; N=$2; [ -f $R ] && [ -f $N ] || fail "補正器が無い"
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }; [ $(free) -ge 5 ] || fail "空きが 5GB 未満"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
H0=$D0/head_t2.pt; H=$D/head_t3.pt
sm() {   # 札 物差し
  [ "$(cat $D/$1_$2_?.log | grep -c EVAL_DONE)" = 3 ] || fail "評価 $1 $2"
  ./venv/bin/python - $D/$1_$2 $1 $2 <<'PYEOF'
import json, glob, sys, time
R = sum((json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "_?.json"))), []); S = [r for r in R if r["success"]]; md = lambda k: sorted(r.get(k, 0) for r in S)[len(S) // 2] if S else "-"
print(time.strftime("%H:%M"), sys.argv[2], sys.argv[3] + ": 成功", len(S), "/", len(R), "ep0", sum(r["ep"] == 0 for r in S), "ep1", sum(r["ep"] == 1 for r in S), "持ち上げ", sum(r["lift"] > .03 for r in R), "衝突", sum(bool(r["collided"]) for r in R), "| 成功本の中央 step", md("steps"), "jerk", md("jerk"), "| 課題別 " + " ".join("%s %d/%d" % (t[9:20], sum(r["success"] for r in R if r["task"] == t), sum(r["task"] == t for r in R)) for t in sorted({r["task"] for r in R})) if sys.argv[3].startswith("o") else "", flush=True)
PYEOF
}
evo() {   # 札 頭 Qwen の答え 物差しの札 → 公式 3 課題 × init 0〜9
  local P=(); for k in 0 1 2; do EVAL_EPS=10 caffeinate -i $PY $S/mini4.py eval --ref $R --head $2 --list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $3 --shard $k/3 --out $D/$1_$4_$k.json > $D/$1_$4_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done; sm $1 $4; }
# 1) 収集: 公式 3 課題 × init 10〜49 × 3 種(種ごとに運転の混ぜ方と見当のずれが変わる)
for sd in 131 132 133; do
  P=(); for k in 0 1 2; do TEACH_INIT=$F/init_files/libero_t3 TEACH_LO=10 TT_INHAND=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks $S/off3_bddl --out $D/o1 --seed $sd --eps 40 --shard $k/3 --head $H0 --beta .3 > $D/teacho_${sd}_$k.log 2>&1 < /dev/null & P+=($!); done
  for p in $P; do wait $p; done
  [ "$(cat $D/teacho_${sd}_?.log | grep -c TEACH_DONE)" = 3 ] || fail "収集 $sd"
  echo "$(date '+%H:%M') 収集 種 $sd: $(grep -h TEACH_DONE $D/teacho_${sd}_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}') 累計 $(ls $D/o1 | wc -l | tr -d ' ') 本"
done
[ $(ls $D/o1 | wc -l) -ge 300 ] || fail "収集が 300 本に届かない"
# 2) 学習
[ $(free) -ge 4 ] || fail "空きが 4GB 未満"
$PY $S/mini3.py train --data $D0/rl,$D0/rlu,$D0/rlp,$D0/rl2,$D0/rlu2,$D0/r1,$D0/u1,$D0/r2,$D0/u2,$D/o1 --head $H 2>&1 | grep -E '試行|周 60|Error|Traceback'
[ -f $H ] || fail "頭 t3 が出来ない"
# 3) 評価: o(Qwen 旧)・o(s6 の新 Qwen があれば)・u40・gtrh
evo t3 $H $S/ground_off4.json o
if [ -f $S/ground_off5.json ]; then evo t3 $H $S/ground_off5.json oq; fi
P=(); for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H --qwen-json $S/ground811_u40.json --shard $k/3 --out $D/t3_u_$k.json > $D/t3_u_$k.log 2>&1 < /dev/null & P+=($!); done
for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground_gtrh.json --shard $k/3 --out $D/t3_g_$k.json > $D/t3_g_$k.log 2>&1 < /dev/null & P+=($!); done
for p in $P; do wait $p; done; sm t3 u; sm t3 g
rm -f $L; echo S7_DONE
