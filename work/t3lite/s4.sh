#!/bin/zsh
# ★ 11/11 14:50 s4 = 無人で回すための受け皿(ユーザーの指示)。
#   s2c(pid 53771)と s3d(pid 83001)が終わる(か止まる)のを待ち、s3d と同じ手順を「済んだ段は飛ばして」続きから回す。S3D_DONE まで行っていれば DAgger の 3・4 周目だけ足す。
#   s3d との違い: 評価が落ちたら 1 回やり直し、だめなら飛ばして続ける / 収集が落ちたら途中の出力を脇へ退けて 1 回やり直し、だめなら停止 / 150 分どこにも書き込みが無ければ子を止める(固まり対策)
setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; S=work/t3lite; D=$S/mini25; E=$S/perc6ev; F=$HOME/dev/PARC2026_final/compe/t3/assets
P2=53771; P3=83001
alive() { ps -p $1 -o command= 2>/dev/null | grep -q "$2"; }
while alive $P2 s2c.sh || alive $P3 s3d.sh; do
  sleep 120
  if [ -z "$(find $D $E $S/s2c.out $S/s3d.out -type f -mmin -150 2>/dev/null | head -1)" ]; then
    echo "$(date '+%H:%M') 150 分 書き込みが無い → 鎖の子を止める"
    for p in $(ps -axo pid=,ppid=,comm= | awk -v a=$P2 -v b=$P3 '($2==a||$2==b) && $3 !~ /sleep/ {print $1}'); do kill $p 2>/dev/null; done
    sleep 600
  fi
done
echo "$(date '+%H:%M') s2c・s3d が終了。s3d の最後: $(tail -1 $S/s3d.out | cut -c1-120)"
if [ -f $L ]; then set -- $(cat $L); if ! ps -p ${2:-0} > /dev/null 2>&1; then echo "残った札を外す: $(cat $L)"; rm -f $L; fi; fi
while [ -f $L ]; do sleep 30; done; echo "s4 $$" > $L; trap 'rm -f $L' EXIT
free() { df -k ~ | tail -1 | awk '{print int($4/1048576)}'; }
if [ -f $D/refiners.txt ]; then set -- $(cat $D/refiners.txt); R=$1; N=$2
else
  K=$($PY -c "
import json,glob
ok=lambda k: all(len(glob.glob('$E/%s_%s_?.json'%(k,w)))==3 for w in 'gu'); n=lambda k: sum(r['success'] for f in glob.glob('$E/%s_[gu]_?.json'%k) for r in json.load(open(f)))
c=[k for k in 'ABC' if ok(k)]; print(max(c, key=lambda k: (n(k), -'ABC'.index(k))) if c else 'A', {k: n(k) for k in c})")
  echo "s3d が補正器を決める前に止まった → 完走した組から選ぶ: $K"
  case ${K%% *} in A) R=$S/refd/dref5.pt; N=$S/refd/near5.pt;; B) R=$S/refd/dref6.pt; N=$S/refd/near6.pt;; C) R=$S/refd/dref6.pt; N=$S/refd/near6b.pt;; esac
  echo "$R $N" > $D/refiners.txt
fi
if [ ! -f $R ] || [ ! -f $N ]; then echo "補正器が無い → 停止"; exit 1; fi
echo "補正器: $R $N"
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 SENSE_CLIP=.1 SENSE_GATE=.012 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 BOW_TYPE=1 HFEAT=1
export NEAR=$N WIDE=1 MISSW=.002 PLACE_CLIP=.005 RVIS2=1 RIMV_AX=1 MOVEOPEN=1 OPENDESC=1 CARRYH=.13 STALLOPEN=1 AEMA=.3
unset BOW BOW_ZERO RIM RIM_SIDE HELD_W RETRY RULE4 YHOLD WIDEW GOFS
waitp() {   # $1 = 分、残り = pid。時間を過ぎたら止める
  local T=$1; shift; ( sleep $((T * 60)); kill $@ 2>/dev/null ) & local WD=$!
  for p in $@; do wait $p || true; done; kill $WD 2>/dev/null
}
ok3() { [ "$(cat $D/$1_$2_?.log 2>/dev/null | grep -c EVAL_DONE)" = 3 ]; }
run1() {   # $1 頭 $2 札 $3 物差し(u / g / o)を 3 本で起動し pid を EP へ足す
  for k in 0 1 2; do
    case $3 in
      u) caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --qwen-json $S/ground811_u40.json --shard $k/3 --out $D/$2_u_$k.json > $D/$2_u_$k.log 2>&1 < /dev/null & EP+=($!);;
      g) caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --list work/evalcfg/t3_gtrh.txt --bddl $S/gtr_bddl --init-dir work/t3_gtr_init_h --qwen-json $S/ground_gtrh.json --shard $k/3 --out $D/$2_g_$k.json > $D/$2_g_$k.log 2>&1 < /dev/null & EP+=($!);;
      o) EVAL_EPS=10 caffeinate -i $PY $S/mini4.py eval --ref $R --head $1 --list work/evalcfg/t3_off3.txt --bddl $F/bddl_files/libero_t3 --init-dir $F/init_files/libero_t3 --qwen-json $S/ground_off4.json --shard $k/3 --out $D/$2_o_$k.json > $D/$2_o_$k.log 2>&1 < /dev/null & EP+=($!);;
    esac
  done; }
ev() {   # $1 頭 $2 札 $3 物差し(既定 "u g o")。済んでいる物差しは飛ばす
  W=${3:-u g o}; EP=()
  for w in u g; do if [[ $W == *$w* ]] && ! ok3 $2 $w; then run1 $1 $2 $w; fi; done
  if [ ${#EP} -gt 0 ]; then waitp 180 $EP; fi
  EP=(); if [[ $W == *o* ]] && ! ok3 $2 o; then run1 $1 $2 o; waitp 90 $EP; fi
  for w in ${=W}; do
    if ! ok3 $2 $w; then echo "$(date '+%H:%M') 評価が完走せず $2 $w → 1 回やり直す"; EP=(); run1 $1 $2 $w; waitp 180 $EP; fi
    if ! ok3 $2 $w; then echo "$(date '+%H:%M') 評価が 2 回完走せず $2 $w(飛ばして続ける)"; continue; fi
    $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$D/$2_${w}_?.json'))),[]); S=[r for r in R if r['success']]; md=lambda k: sorted(r.get(k,0) for r in S)[len(S)//2] if S else '-'
print('$(date '+%H:%M') $2 $w: 成功',len(S),'/',len(R),'ep0',sum(r['ep']==0 for r in S),'持ち上げ',sum(r['lift']>.03 for r in R),'衝突',sum(r['collided'] for r in R),'| 成功本の中央 step',md('steps'),'jerk',md('jerk'),'経路',md('path'), '| 課題別', ' '.join('%s %d/%d' % (t[9:20], sum(r['success'] for r in R if r['task']==t), sum(r['task']==t for r in R)) for t in sorted({r['task'] for r in R})) if '$w'=='o' else '')"
  done; }
n() { $PY -c "
import json,glob; print(sum(r['success'] for w in '${2:-ugo}' for f in glob.glob('$D/$1_%s_?.json' % w) for r in json.load(open(f))))"; }
td() { [ "$(cat $D/$1_$2_?.log 2>/dev/null | grep -c TEACH_DONE)" = 6 ]; }
teach1() {   # $1 = 周、$2 = 頭、$3 = g / u
  TP=(); for k in 0 1 2 3 4 5; do
    if [ $3 = g ]; then TT_INHAND=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --out $D/r$1 --seed $(($1+91)) --eps 6 --shard $k/6 --head $2 --beta .3 > $D/teach_$1_$k.log 2>&1 < /dev/null & TP+=($!)
    else TT_INHAND=1 ENDS_ALL=1 DRIVE_TRUE=.6 PRIOR_PLACE_SIG=.004 caffeinate -i $PY $S/mini4.py teach --ref $R --tasks work/t3_u55 --out $D/u$1 --seed $(($1+101)) --eps 4 --shard $k/6 --head $2 --beta .3 > $D/teachu_$1_$k.log 2>&1 < /dev/null & TP+=($!); fi
  done; waitp 360 $TP; }
teach() {   # 済んでいる半分は飛ばす。途中で落ちた出力は消さずに脇へ退けてからやり直す
  for h in g u; do
    if [ $h = g ]; then T=teach; O=$D/r$1; else T=teachu; O=$D/u$1; fi
    if td $T $1; then continue; fi
    for try in 1 2; do
      if [ -d $O ]; then mv $O $O.part.$(date +%s); echo "途中の出力を退けた: $O"; fi
      teach1 $1 $2 $h; if td $T $1; then break; fi; echo "$(date '+%H:%M') 収集が完走せず $h 周 $1(試行 $try)"
    done
    if ! td $T $1; then echo "収集が 2 回完走せず停止 $h 周 $1"; exit 1; fi
  done
  echo "$(date '+%H:%M') 収集 周 $1: gtr $(grep -h TEACH_DONE $D/teach_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}') u55 $(grep -h TEACH_DONE $D/teachu_$1_?.log | awk '{s+=$3;n+=$4} END{print s"/"n}')"; }
tr() { $PY $S/mini3.py train --data $1 --head $2 2>&1 | grep -E '試行|周 60|Error|Traceback'; if [ ! -f $2 ]; then echo "頭が出来ず停止 $2"; exit 1; fi; }
if [ $(free) -lt 5 ]; then echo "空きが 5GB 未満 → 停止"; exit 1; fi
DATA=$D/rl,$D/rlu,$D/rlp,$D/rl2,$D/rlu2; H=$D/head_t0.pt
X=(YHOLD=1 WIDEW=.0396 GOFS=1)
ev $H t0
export $X; ev $H t0x; RULE4=1 ev $H rvx; unset YHOLD WIDEW GOFS
RULE4=1 ev $H rv o
A0=$(n t0); A1=$(n t0x); echo "頭 t0(u + g + o): 旗なし $A0 旗 X $A1 | 規則: 旗 X $(n rvx)(o だけ: 旗なし $(n rv o) 旗 X $(n rvx o))"
if [ $((A1 - A0)) -ge -1 ]; then export $X; echo "旗 X を採る"
else
  YHOLD=1 ev $H t0h; A2=$(n t0h); echo "頭 t0 yaw 保持だけ: $A2"
  if [ $((A2 - A0)) -ge -1 ]; then export YHOLD=1; echo "yaw 保持だけ採る"; else echo "旗は採らない"; fi
fi
for r in 1 2 3 4; do
  if [ $(free) -lt 4 ]; then echo "空きが 4GB 未満 → 停止"; exit 1; fi
  teach $r $H; DATA="$DATA,$D/r$r,$D/u$r"; H=$D/head_t$r.pt
  if [ ! -f $H ]; then tr $DATA $H; fi; ev $H t$r
done
echo S4_DONE
