#!/bin/zsh
# ★ 11/12 04:30 s7d(s7c は sm・evo の定義が抜けていたので走る前に止めて置き換え)。s6 の結果 = 新しい Qwen(ft12k/ft12p)で公式 3 課題 × init 0〜9 が頭 t2 で 17 → 26/30(規則 27・本 6/10・ep0 3/3)。
#   0a) Qwen の採否(u40・gtrh が旧 Qwen の合計から 6 本を超えて減らなければ新。公式は +9 本なので少しの減りは許す)
#   0b) HDEB=3 HOLDC=.02 の採否(採った Qwen で u40・gtrh・o。u+g が −2 以内 かつ o が −1 以内なら両方。駄目なら HDEB だけで同じ判定)
#   0c) 提出の置き場 work/t3sub_t を組み(t3sub_s の写し + 採った Qwen + 採った旗を既定に)、env -i のサーバ 3 本で u40 通しと公式 4 課題 × init 0〜9。標準出力の行数も数える
#   1〜3) 公式 init 10〜49 の DAgger(途中画面 MIDGT つき)→ 頭 t3 → o・u40・gtrh。出力 work/t3lite/s7d.out、印 S7D_SUB_DONE(0c まで)・S7D_DONE
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini26; D0=$S/mini25; F=$HOME/dev/PARC2026_final/compe/t3/assets; O=$HOME/dev/PARC2026_pre/$D; setopt null_glob
until grep -qE "S6_DONE|停止" $S/s6.out 2>/dev/null; do sleep 30; done
while [ -f $L ]; do sleep 30; done; echo "s7d $$" > $L; SP=(); fail() { echo "$(date '+%H:%M') 停止: $1"; for p in $SP; do kill $p 2>/dev/null; done; rm -f $L; exit 1; }
[ -f $D/refiners.txt ] || fail "補正器の選択が無い"; set -- $(cat $D/refiners.txt); R=$1; N=$2; [ -f $R ] && [ -f $N ] || fail "補正器が無い"
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }; [ $(free) -ge 5 ] || fail "空きが 5GB 未満"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
H0=$D0/head_t2.pt; H=$D/head_t3.pt
sm() {
  [ "$(cat $D/$1_$2_?.log | grep -c EVAL_DONE)" = 3 ] || fail "評価 $1 $2"
  $PY - $D/$1_$2 $1 $2 <<'PYEOF'
import json, glob, sys, time
R = sum((json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "_?.json"))), []); S = [r for r in R if r["success"]]; md = lambda k: sorted(r.get(k, 0) for r in S)[len(S) // 2] if S else "-"
print(time.strftime("%H:%M"), sys.argv[2], sys.argv[3] + ": 成功", len(S), "/", len(R), "ep0", sum(r["ep"] == 0 for r in S), "持ち上げ", sum(r["lift"] > .03 for r in R), "衝突", sum(bool(r["collided"]) for r in R), "| 成功本の中央 step", md("steps"), "jerk", md("jerk"), "| 課題別 " + " ".join("%s %d/%d" % (t[9:20], sum(r["success"] for r in R if r["task"] == t), sum(r["task"] == t for r in R)) for t in sorted({r["task"] for r in R})) if sys.argv[3] == "o" else "", flush=True)
PYEOF
}

evo() {   # 札 頭 Qwen の答え 物差しの名 → 公式 3 課題 × init 0〜9
  local P=(); for k in 0 1 2; do EVAL_EPS=10 caffeinate -i $PY $S/mini4.py eval --ref $R --head $2 --list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $3 --shard $k/3 --out $D/$1_$4_$k.json > $D/$1_$4_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done; sm $1 $4; }
evug() {   # 札 頭 → u40・gtrh(採った Qwen の答え QU・QG)
  local P=(); for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $2 --qwen-json $QU --shard $k/3 --out $D/$1_u_$k.json > $D/$1_u_$k.log 2>&1 < /dev/null & P+=($!); done
  for k in 0 1 2; do caffeinate -i $PY $S/mini4.py eval --ref $R --head $2 --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $QG --shard $k/3 --out $D/$1_g_$k.json > $D/$1_g_$k.log 2>&1 < /dev/null & P+=($!); done
  for p in $P; do wait $p; done; sm $1 u; sm $1 g; }
cnt() {   # 札_物差し … → 成功の合計
  ./venv/bin/python - $D "$@" <<'PYEOF'
import json, glob, sys
print(sum(r["success"] for t in sys.argv[2:] for f in glob.glob(sys.argv[1] + "/" + t + "_?.json") for r in json.load(open(f))))
PYEOF
}
# 0a) Qwen
[ "$(cat $D/q12_u_?.log $D/q12_g_?.log | grep -c EVAL_DONE)" = 6 ] || fail "s6 の q12 u・g が揃っていない"
if [ $(cnt q12_u q12_g) -ge $(( $(cnt t2_u t2_g) - 6 )) ]; then QN=new; QU=$S/ground12_u40.json; QG=$S/ground12_gtrh.json; QO=$S/ground_off5.json; B=q12
else QN=old; QU=$S/ground811_u40.json; QG=$S/ground_gtrh.json; QO=$S/ground_off4.json; B=t2; fi
echo "$(date '+%H:%M') Qwen: $QN(u+g 新 $(cnt q12_u q12_g)・旧 $(cnt t2_u t2_g)、o 新 $(cnt q12_o)・旧 $(cnt t2_o))"
# 0b) 旗
okq() { [ $(cnt $1_u $1_g) -ge $(( $(cnt ${B}_u ${B}_g) - 2 )) ] && [ $(cnt $1_o) -ge $(( $(cnt ${B}_o) - 1 )) ]; }
export HDEB=3 HOLDC=.02; evo hc $H0 $QO o; evug hc $H0
if okq hc; then echo "$(date '+%H:%M') 採用: HDEB=3 HOLDC=.02"
else unset HOLDC; evo h3 $H0 $QO o; evug h3 $H0
  if okq h3; then echo "$(date '+%H:%M') 採用: HDEB=3 だけ"; else unset HDEB; echo "$(date '+%H:%M') 採用なし"; fi; fi
echo "HDEB=${HDEB:-0} HOLDC=${HOLDC:-} QWEN=$QN" > $D/flags_s7d.txt
# 0c) 提出の置き場 + 通し(サーバは env -i = 採点と同じく環境変数なし)
T=work/t3sub_t; rm -rf $T; cp -Rc work/t3sub_s $T || fail "写し"; rm -rf $T/__pycache__
if [ $QN = new ]; then rm -rf $T/model_weights/qwen $T/model_weights/qwen_place; cp -Rc work/t3sub_r/model_weights/qwen work/t3sub_r/model_weights/qwen_place $T/model_weights/ || fail "Qwen の写し"; fi
./venv/bin/python - $T/policy_server.py "${HDEB:-0}" "${HOLDC:-}" <<'PYEOF'
import sys
p, hd, hc = sys.argv[1:4]; s = open(p).read()
a = 'environ.get("T3_HDEB", 0)'; b = 'environ.get("T3_HOLDC", "")'; assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, 'environ.get("T3_HDEB", %s)' % hd).replace(b, 'environ.get("T3_HOLDC", "%s")' % hc); open(p, "w").write(s); compile(s, p, "exec"); print("既定: T3_HDEB", hd, "T3_HOLDC", repr(hc))
PYEOF
[ $? = 0 ] || fail "既定の書き換え"
cmp -s $T/model_weights/head.pt $H0 || fail "置き場の頭が t2 でない"
for k in 0 1 2; do mkdir -p work/t3sub/off_$k; rm -f work/t3sub/off_$k/*.bddl; done
k=0; for n in $(cat work/evalcfg/t3_off4.txt); do cp $F/bddl_files/libero_t3/$n.bddl work/t3sub/off_$((k % 3))/; k=$((k+1)); done
cd $T; for k in 0 1 2; do p=$((8751+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvt_$p.out 2> $O/srvt_$p.err < /dev/null & SP+=($!); done; cd ../..
for t in $(seq 90); do n=0; for k in 0 1 2; do curl -sf -m 2 http://127.0.0.1:$((8751+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 3 ] && break; sleep 10; done
[ $n = 3 ] || fail "提出サーバが起動しない($n/3)"
for k in 0 1 2; do wc -l < $O/srvt_$((8751+k)).out | tr -d ' ' > $O/srvt_$((8751+k)).n0; done
e2e() {   # 札 bddl の置き場の頭 init の置き場 本数
  local P=(); for k in 0 1 2; do caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8751+k)) --bddl-dir work/t3sub/$2_$k --init-dir $3 --limit 0 --episodes $4 --max-steps 300 --out $O/$1_$k.json > $O/$1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
  ./venv/bin/python - $O/$1 $1 <<'PYEOF'
import json, sys, time, os
R = sum((json.load(open(sys.argv[1] + "_%d.json" % k)) for k in range(3) if os.path.exists(sys.argv[1] + "_%d.json" % k)), []); ok = [r for r in R if r["done"] and not r["collided"]]
print(time.strftime("%H:%M"), "提出サーバ", sys.argv[2] + ": 成功", len(ok), "/", len(R), "ep0", sum(r["ep"] == 0 for r in ok), "ep0,1", sum(r["ep"] < 2 for r in ok), "持ち上げ", sum(r["obj_lift_max"] > .03 for r in R), "衝突", sum(bool(r["collided"]) for r in R), "| 課題別 " + " ".join("%s %d/%d" % (t[9:22], sum(r["task"] == t for r in ok), sum(r["task"] == t for r in R)) for t in sorted({r["task"] for r in R})) if len(R) <= 40 else "", flush=True)
PYEOF
}
e2e subo off $F/init_files/libero_t3 10
e2e subu u40 work/t3_u55_init 2
for k in 0 1 2; do p=$((8751+k)); echo "標準出力 $p: 起動時 $(cat $O/srvt_$p.n0) 行 → 終了時 $(wc -l < $O/srvt_$p.out | tr -d ' ') 行"; done; head -3 $O/srvt_8751.out | cut -c1-300
for p in $SP; do kill $p 2>/dev/null; done; SP=(); sleep 5
echo "$(date '+%H:%M') S7D_SUB_DONE"
# 1) 収集: 公式 3 課題 × init 10〜49 × 3 種(★ MIDGT: 途中の正面画像 + 正解を 25 step おきに gt_mid_o へ)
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
# 3) 評価(採った Qwen・採った旗): o・u40・gtrh
evo t3 $H $QO o; evug t3 $H
rm -f $L; echo S7D_DONE
