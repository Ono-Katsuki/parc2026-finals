#!/bin/zsh
# 11/15 夜 LB の読み直し(点 = done の数 × 0.144 → 滑らかさが失敗の回も含めた平均で決まっている疑い)。
# 公式 4 課題 × 2・聞き直しなしで、(a) 11/15 提出の形(LFR 0)と (b) いまの既定 を軌跡つきで通し、失敗の回も入れた 9 項目を比べる
cd ~/dev/PARC2026_pre; S=work/t3lite; F=$HOME/dev/PARC2026_final/compe/t3/assets; L=work/t2eval/.mac_busy
until ( set -o noclobber; echo "trajab $$" > $L ) 2>/dev/null; do sleep 20; done
rm -rf $S/fxh/traj_a $S/fxh/traj_b
PARC_T3_TRAJ=$S/fxh/traj_a XENV="T3_REQ=0 T3_LFR=0 T3_LFRO=0" $S/e2eqx.sh tj_a work/t3sub_g $F/bddl_files/libero_t3 $F/init_files/libero_t3 2 8831 > $S/fxh/tj_a.out 2>&1 < /dev/null; sleep 15
PARC_T3_TRAJ=$S/fxh/traj_b XENV="T3_REQ=0" $S/e2eqx.sh tj_b work/t3sub_g $F/bddl_files/libero_t3 $F/init_files/libero_t3 2 8832 > $S/fxh/tj_b.out 2>&1 < /dev/null
rm -f $L; echo "$(date +%H:%M) TRAJAB_DONE"
