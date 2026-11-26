#!/bin/zsh
# ★ 11/12 公式の置き方(体の z 軸が上)の init: 土台を 10 種ぶん書き出し → 対象物を置き直す。出力 work/t3_gtr_init_z(課題ごと 16 本まで)
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; ST=work/t3lite
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1
P=(); for k in 0 1 2; do env BDDL=$ST/zup_bddl SHARD=$k/3 $PY $ST/dump_gtr_init.py work/t3_gtr_init_zb 910001,910002,910003,910004,910005,910006,910007,910008,910009,910010 > $ST/zup_dump_$k.log 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date '+%H:%M') 土台 $(ls work/t3_gtr_init_zb | wc -l) 課題"
$PY $ST/make_init_zup.py --bddl-dir $ST/zup_bddl --base-dir work/t3_gtr_init_zb --out work/t3_gtr_init_z --n 16 --tries 90 --seed 1 2>&1 | grep -v -i "warn\|gym\|migrat\|upgrade\|mesh_vert"
echo ZUP_GEN_DONE
