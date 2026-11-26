#!/bin/zsh
# ★ 11/12 06:00 s7e = s7d の 0c の残りと 1〜3 を、本の掴む点 8.5cm(GOFSZ=.085)でやり直す。
#   公式の本 init 1・4・7 の落ちは近くの高さの読みが 1.6〜2.8cm 浅く、指が上端の上で空を掴むのが原因。掴む点を 10 → 8.5cm に下げると 規則 7 → 10/10・頭 t2 8 → 10/10、u40・gtrh の本の課題は 2/10・1/20 のまま。
#   0) work/t3sub_t のサーバの掴む点を 8.5cm に書き換え、env -i のサーバ 3 本で公式 4 課題 × init 0〜9(印 S7E_SUB_DONE)
#   1〜3) 公式 init 10〜49 の DAgger(MIDGT つき・出力 o2)→ 頭 t3 → o・u40・gtrh(比べる相手 = 頭 t2: u 25・g 60・o は t2g で測る)。出力 work/t3lite/s7e.out、印 S7E_DONE
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini26; D0=$S/mini25; F=$HOME/dev/PARC2026_final/compe/t3/assets; O=$HOME/dev/PARC2026_pre/$D; setopt null_glob
while [ -f $L ]; do sleep 30; done; echo "s7e $$" > $L; SP=(); fail() { echo "$(date '+%H:%M') 停止: $1"; for p in $SP; do kill $p 2>/dev/null; done; rm -f $L; exit 1; }
[ -f $D/refiners.txt ] || fail "補正器の選択が無い"; set -- $(cat $D/refiners.txt); R=$1; N=$2; [ -f $R ] && [ -f $N ] || fail "補正器が無い"
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }; [ $(free) -ge 5 ] || fail "空きが 5GB 未満"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1 NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3 YHOLD=1 WIDEW=.0396 GOFS=1
export HDEB=3 HOLDC=.02 GOFSZ=.085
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
QN=new; QU=$S/ground12_u40.json; QG=$S/ground12_gtrh.json; QO=$S/ground_off5.json
T=work/t3sub_t; [ -f $T/policy_server.py ] || fail "置き場が無い"
./venv/bin/python - $T/policy_server.py <<'PYEOF'
import sys
p = sys.argv[1]; s = open(p).read(); a = 'self.gofs = np.array([0.0, 0.0, 0.10])   # 物の種類で決まる掴む点のずれ(本 = 中心の 10cm 上の縁。'; assert s.count(a) == 1
s = s.replace(a, 'self.gofs = np.array([0.0, 0.0, 0.085])   # 物の種類で決まる掴む点のずれ(本 = 底から 8.5cm = 上端の 3.9cm 下。11/12 10 → 8.5cm。'); open(p, 'w').write(s); compile(s, p, 'exec'); print('既定: 本の掴む点 8.5cm')
PYEOF
[ $? = 0 ] || fail "掴む点の書き換え"
cmp -s $T/model_weights/head.pt $H0 || fail "置き場の頭が t2 でない"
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
e2e subo2 off $F/init_files/libero_t3 10
for k in 0 1 2; do p=$((8751+k)); echo "標準出力 $p: 起動時 $(cat $O/srvt_$p.n0) 行 → 終了時 $(wc -l < $O/srvt_$p.out | tr -d ' ') 行"; done; head -3 $O/srvt_8751.out | cut -c1-300
for p in $SP; do kill $p 2>/dev/null; done; SP=(); sleep 5
echo "$(date '+%H:%M') S7E_SUB_DONE"
# 1) 収集: 公式 3 課題 × init 10〜49 × 3 種(★ MIDGT: 途中の正面画像 + 正解を 25 step おきに gt_mid_o へ)
for sd in 131 132 133; do
  P=(); for k in 0 1 2; do MIDGT=$S/gt_mid_o TEACH_INIT=$F/init_files/libero_t3 TEACH_LO=10 TT_INHAND=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks $S/off3_bddl --out $D/o2 --seed $sd --eps 40 --shard $k/3 --head $H0 --beta .3 > $D/teacho2_${sd}_$k.log 2>&1 < /dev/null & P+=($!); done
  for p in $P; do wait $p; done
  [ "$(cat $D/teacho2_${sd}_?.log | grep -c TEACH_DONE)" = 3 ] || fail "収集 $sd"
  echo "$(date '+%H:%M') 収集 種 $sd: $(grep -h TEACH_DONE $D/teacho2_${sd}_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}') 累計 $(ls $D/o2 | wc -l | tr -d ' ') 本"
done
[ $(ls $D/o2 | wc -l) -ge 300 ] || fail "収集が 300 本に届かない"
# 2) 学習
[ $(free) -ge 4 ] || fail "空きが 4GB 未満"
$PY $S/mini3.py train --data $D0/rl,$D0/rlu,$D0/rlp,$D0/rl2,$D0/rlu2,$D0/r1,$D0/u1,$D0/r2,$D0/u2,$D/o2 --head $H 2>&1 | grep -E '試行|周 60|Error|Traceback'
[ -f $H ] || fail "頭 t3 が出来ない"
# 3) 評価(採った Qwen・採った旗): o・u40・gtrh
evo t2g $H0 $QO o; evo t3 $H $QO o; evug t3 $H
rm -f $L; echo S7E_DONE
