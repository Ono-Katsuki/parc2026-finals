#!/bin/zsh
# ★ 11/12 s7c(s7 に 0 段 = HDEB・HOLDC の採否を足したもの。s7・s7b は走る前に止めた): 頭を公式の作りの init で DAgger。s5 で頭 t2 は公式 3 課題 17/30(規則 19)・スープ 7/10(規則 9)で ep0 を落とす → 公式 3 課題 × 公式 init 10〜49(0〜9 は物差しのまま)を
#   頭 t2 + 先生の混ぜ運転で 3 種(360 本)集め、これまでのデータに足して頭 t3。物差し: o(Qwen 旧 / s6 の新)・u40・gtrh を頭 t2(s5)と比べる。出力 work/t3lite/s7.out、終わりの印 S7C_DONE
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini26; D0=$S/mini25; F=$HOME/dev/PARC2026_final/compe/t3/assets; setopt null_glob
until grep -qE "S6_DONE|停止" $S/s6.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "s7 $$" > $L; fail() { echo "$(date '+%H:%M') 停止: $1"; rm -f $L; exit 1; }
[ -f $D/refiners.txt ] || fail "補正器の選択が無い"; set -- $(cat $D/refiners.txt); R=$1; N=$2; [ -f $R ] && [ -f $N ] || fail "補正器が無い"
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }; [ $(free) -ge 5 ] || fail "空きが 5GB 未満"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
H0=$D0/head_t2.pt; H=$D/head_t3.pt
# 0) ★ 11/12 03:25: 持ち判定の揺れ止め HDEB=3 と、運搬中の見立て HOLDC=.02 の採否を頭 t2 で u40・gtrh に当てて決める(s5 の頭 t2 = 旗なし: u 22・g 60)。
#    公式 3 課題 × init 0〜9 では 旗なし 17 → HDEB 20 → HDEB + HOLDC 22/30(スープ 7 → 10 → 10・step 149 → 135、本 0 → 0 → 2)。
#    a) 両方入れて u + g が旗なしから 2 本を超えて減らなければ両方採用。b) 駄目なら HDEB だけで測り、同じ基準で採否。以降の収集・評価は採った旗で回す(頭の入力の計算が変わるので収集から揃える)
ev0() {   # 札 → u40・gtrh を頭 t2 で
  P=(); for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H0 --qwen-json $S/ground811_u40.json --shard $k/3 --out $D/$1_u_$k.json > $D/$1_u_$k.log 2>&1 < /dev/null & P+=($!); done
  for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $H0 --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground_gtrh.json --shard $k/3 --out $D/$1_g_$k.json > $D/$1_g_$k.log 2>&1 < /dev/null & P+=($!); done
  for p in $P; do wait $p; done; sm $1 u; sm $1 g; }
okq() {   # 札 → 旗なし(t2)から合計 2 本を超えて減っていなければ 1
  ./venv/bin/python - $D $1 <<'PYEOF'
import json, glob, sys
n = lambda t: sum(r["success"] for f in glob.glob(sys.argv[1] + "/" + t + "_?.json") for r in json.load(open(f)))
print(1 if n(sys.argv[2] + "_u") + n(sys.argv[2] + "_g") >= n("t2_u") + n("t2_g") - 2 else 0)
PYEOF
}
export HDEB=3 HOLDC=.02; ev0 hc
if [ "$(okq hc)" = 1 ]; then echo "$(date '+%H:%M') 採用: HDEB=3 HOLDC=.02"
else unset HOLDC; ev0 h3
  if [ "$(okq h3)" = 1 ]; then echo "$(date '+%H:%M') 採用: HDEB=3 だけ"; else unset HDEB; echo "$(date '+%H:%M') 採用なし"; fi; fi
echo "HDEB=${HDEB:-0} HOLDC=${HOLDC:-}" > $D/flags_s7c.txt
# (★ 03:05 MIDGT: 収集の途中の正面画像 + 正解を 25 step おきに work/t3lite/gt_mid_o へ。Qwen を一定間隔で聞き直す形の学習例)
# 1) 収集: 公式 3 課題 × init 10〜49 × 3 種(種ごとに運転の混ぜ方と見当のずれが変わる)
for sd in 131 132 133; do
  P=(); for k in 0 1 2; do MIDGT=$S/gt_mid_o TEACH_INIT=$F/init_files/libero_t3 TEACH_LO=10 TT_INHAND=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks $S/off3_bddl --out $D/o1 --seed $sd --eps 40 --shard $k/3 --head $H0 --beta .3 > $D/teacho_${sd}_$k.log 2>&1 < /dev/null & P+=($!); done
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
rm -f $L; echo S7C_DONE
