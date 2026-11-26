#!/bin/zsh
# ★ 11/17 d9_b の片側(cs_1)がサーバ停止(外からの終了シグナル、04:32)で 8 本で終わった → その片側だけ測り直す。印 D9C_DONE
cd ~/dev/PARC2026_pre || exit 1; ST=work/t3lite; L=work/t2eval/.mac_busy
while ps -axo command | grep -q "[e]2eq_d9b.sh"; do sleep 30; done
until ( set -o noclobber; echo "d9c $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
XENV="T3_CAMNET=1" VIS_ONLY=bg EXTRA="--meta work/t3_train/BENCH.json --cond-hard --cond-seed 951" $ST/e2eqx.sh d9_b2_1 work/t3sub_i work/t3sub/cs_1 work/t3_gtr_init_h 2 8841 > $ST/fxh/d9_b2_1.out 2>&1 < /dev/null
echo "$(date +%H:%M) d9_b2_1: $(grep -ah '合計' $ST/fxh/d9_b2_1.out)"; echo "$(date +%H:%M) D9C_DONE"
