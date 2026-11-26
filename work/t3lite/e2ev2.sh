#!/bin/zsh
# ★ 11/13 e2ev.sh の続き(サーバ 2 本・仕切り箱と配布だけ・ディスク番つき)。元: 新しい提出サーバ work/t3sub_v(向きの網・手首の回転・dref8+near9b・head_c2)を env -i の 3 本で通す: u40(2 回)→ 仕切り箱(8 回)→ 配布 4 課題(10 回)
set -e; setopt null_glob
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; L=work/t2eval/.mac_busy; D=work/t3lite/mini27; O=$HOME/dev/PARC2026_pre/$D; F=$HOME/dev/PARC2026_final/compe/t3/assets

while [ -f $L ]; do sleep 30; done; ( set -o noclobber; echo "e2ev2 $$" > $L )
SP=(); cleanup() { kill $WD 2>/dev/null || true; for p in $SP; do kill $p 2>/dev/null || true; done; rm -f $L; }; trap cleanup EXIT
[ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 6 ] || { echo "ディスクの空きが 6GB 未満で停止"; exit 1; }
cp $D/head_c2.pt work/t3sub_v/model_weights/head.pt
for k in 0 1; do rm -rf work/t3sub/cad_$k; mkdir -p work/t3sub/cad_$k; done
i=0; for t in $(cat work/evalcfg/t3_cad.txt); do cp work/t3lite/gtr_bddl/$t.bddl work/t3sub/cad_$((i%2))/; i=$((i+1)); done; [ $i = 10 ] || { echo "仕切り箱の課題 $i 本で停止"; exit 1; }
for k in 0 1; do rm -rf work/t3sub/offb_$k; mkdir -p work/t3sub/offb_$k; done; i=0; for f in work/t3sub/off_?/*.bddl; do cp $f work/t3sub/offb_$((i%2))/; i=$((i+1)); done; [ $i = 4 ] || { echo "配布の課題 $i 本で停止"; exit 1; }
cd work/t3sub_v; for k in 0 1; do p=$((8771+k)); env -i HOME=$HOME PATH=/usr/bin:/bin ../../venv/bin/python policy_server.py --port $p > $O/srvw_$p.log 2>&1 < /dev/null & SP+=($!); done; cd ../..
( while sleep 30; do [ $(df -g $HOME | tail -1 | awk '{print $4}') -ge 2 ] || { echo "ディスクの空きが 2GB 未満: サーバを止める"; for p in $SP; do kill $p; done; break; }; done ) & WD=$!
for t in $(seq 60); do n=0; for k in 0 1; do curl -sf -m 2 http://127.0.0.1:$((8771+k))/health > /dev/null 2>&1 && n=$((n+1)); done; [ $n = 2 ] && break; sleep 10; done
echo "$(date '+%H:%M') 起動 $n/2"; [ $n = 2 ] || { echo "サーバが起動せず停止"; exit 1; }
run() {   # run <名前> <束> <init の置き場> <回数> <本数>
  P=(); for k in 0 1; do PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 caffeinate -i $PY work/eval_t3_policy.py --server-url http://127.0.0.1:$((8771+k)) --bddl-dir work/t3sub/$2_$k --init-dir $3 --limit 0 --episodes $4 --max-steps 300 --out $O/e2ew_$1_$k.json > $O/e2ew_$1_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p || true; done
  $PY -c "
import json
R=sum((json.load(open(f'$O/e2ew_$1_{k}.json')) for k in range(2)),[])
ok=[r for r in R if r['done'] and not r['collided']]; bk=lambda r:'book' in r['task']
print('$(date '+%H:%M') 提出サーバ v $1: 成功',len(ok),'/',len(R),'ep0',sum(r['ep']==0 for r in ok),'持ち上げ',sum(r['obj_lift_max']>.03 for r in R),'衝突',sum(bool(r['collided']) for r in R),'done で衝突',sum(bool(r['done']) and bool(r['collided']) for r in R),'| 本',sum(bk(r) for r in ok),'/',sum(bk(r) for r in R),'本以外',sum(not bk(r) for r in ok),'/',sum(not bk(r) for r in R),'| step 中央',sorted(r['steps'] for r in ok)[len(ok)//2] if ok else 0)
assert len(R)==$5, len(R)"
}

run c cad work/t3_gtr_init_c 8 80
run o offb $F/init_files/libero_t3 10 40
echo "自前の出力: $(cat $O/srvw_877?.log | grep -v 'INFO:\|Loading weights\|fast path\|resource_tracker\|warnings.warn' | sort | uniq -c | cut -c1-160)"
echo E2EV_DONE
