#!/bin/bash
# ★ 11/20 12:20 向きの網(本・モカ・フライパン)用に、全重ねの画を物の yaw つきで Pod(EGL・64 コア)で撮る。
#   根拠: 掴み方の値(kd と向き)を摂動なしの回の値に差し替えると cs60 全重ね 32 → 39。向き 15 度超のずれは 60 中 7(本 2・フライパン 4 など)。向きの網は全重ねの画を 1 枚も見ていない。
#   学習用 c7y_tr: 学習の init(物差しの init_h は入れない)・半分は物を全周で回して置き直す(C7_JYAW)。検証 c7y_ho: 物差しの init(gtr_h・u55_h)そのまま・別の種。
#   usage: nohup bash /root/sim/yg.sh > /root/sim/yg.out 2>&1 &   印 YG_DONE
cd /root/sim/pre || exit 1; PY=/root/simenv/bin/python; S=work/t3lite; NS=${NS:-20}
export PYTHONPATH=/root/sim/LIBERO-plus PARC_LIBERO=/root/sim/LIBERO-plus PARC_FIN=/root/sim/PARC2026_final MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export C7_FILTER='book|moka|frying_pan' VIS_ONLY="" C7_HOME=1
gen() { o=$1; d=$2; ne=$3; nl=$4; sd=$5; for k in $(seq 0 $((NS-1))); do $PY $S/cam_gen7.py $S/$o $k/$NS $d $ne $nl $sd > $S/${o}_$k.log 2>&1 < /dev/null & done; wait
        echo "$(date +%H:%M) $o $(ls $S/$o | grep -c npz) 枚・課題 $(ls $S/$o | grep -c '\.ok')・印 $(cat $S/${o}_*.log | grep -ac CAMGEN7_DONE)/$NS・エラー $(cat $S/${o}_*.log | grep -ac 'Traceback')"; }
C7_JYAW=0 gen c7y_ho work/t3_gtr_init_h,work/t3_u55_init_h 6 3 12
C7_JYAW=3.1416 gen c7y_tr work/t3_pool_init_synth,work/t3_pool_init,work/t3_u55_train_init,work/t3_gtr_init_z,work/t3_gtr_init_w 24 6 11
for t in "book book" "moka mk" "frypan fp"; do set -- $t; $PY $S/c7_to_yaw.py $S/c7y_ho "$1" $S/yawd/c7y_ho_$2.npz; $PY $S/c7_to_yaw.py $S/c7y_tr "$1" $S/yawd/c7y_tr_$2.npz; done
echo YG_DONE
