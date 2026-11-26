#!/bin/zsh
# ★ 11/22 測定専用: 通しで記録した行動列(fxh/rq_<版>_<組>_tj)をサーバなしで流し直し、関心物でない物の動き(衝突の判定の量)と接触を残す。ロックは取らない(シムだけ・軽い)。
#   usage: work/t3lite/rp.sh "<版:組[:シャード]> ..."   出力 fxh/rp_<版>_<組>_<k>.jsonl(1 行 = 1 回)・.log  印 RAY_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; B="--meta work/t3_train/BENCH.json"; F=$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
for it in ${=1}; do v=${it%%:*}; r=${it#*:}; s=${r%%:*}; ks="0 1"; [ "$r" != "$s" ] && ks=${r#*:}
  case $s in
    off951) bd=work/t3sub/offb; id=$F; ex="--cond-hard --cond-seed 951"; n=10 ;;
    offcl)  bd=work/t3sub/offb; id=$F; ex=""; n=10 ;;
    c951)   bd=work/t3sub/cs; id=work/t3_gtr_init_h; ex="--cond-hard --cond-seed 951"; n=2 ;;
    u951)   bd=work/t3sub/g17_u40; id=work/t3_u55_init_h; ex="--cond-hard --cond-seed 951"; n=2 ;;
    d951)   bd=work/t3sub/drw; id=work/t3_drw_init_h; ex="--cond-hard --cond-seed 951"; n=4 ;;
    *) echo "★ 知らない組 $s"; continue ;;
  esac
  TJ=$PWD/$S/fxh/rq_${v}_${s}_tj; [ -d $TJ ] || { echo "★ 軌跡が無い $TJ"; continue; }
  for k in ${=ks}; do nm=ray_${v}_${s}_$k; [ -s $S/fxh/$nm.jsonl ] && grep -aq 'RAY1_DONE' $S/fxh/$nm.log 2>/dev/null && continue
    rm -f /Users/USER/dev/PARC2026_pre/work/t3lite/fxh/$nm.jsonl
    PARC_T3_RAY=1 PARC_T3_REPLAY=$TJ PARC_T3_REPLAY_OUT=$PWD/$S/fxh/$nm.jsonl ./venv/bin/python work/eval_t3_policy_rdbg.py --server-url http://127.0.0.1:1 --bddl-dir ${bd}_$k --init-dir $id --limit 0 --episodes $n --max-steps 300 ${=B} ${=ex} > $S/fxh/$nm.log 2>&1 < /dev/null && echo RAY1_DONE >> $S/fxh/$nm.log
    echo "$(date +%H:%M) $nm: $(wc -l < $S/fxh/$nm.jsonl) 行"; done
done
echo "$(date +%H:%M) RAY_DONE"
