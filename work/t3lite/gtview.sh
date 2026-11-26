#!/bin/zsh
# ★ 11/16 摂動つきの Qwen 学習例(gt_view)を 3 本並走で作り、掴む点の LoRA(ft13k)を追い学習 → ft19v。出力 work/t3lite/gtview.out、印 GTVIEW_CHAIN_DONE
cd ~/dev/PARC2026_pre; S=work/t3lite; PY=./venv/bin/python; L=work/t2eval/.mac_busy
export HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
die() { echo "$(date +%H:%M) 失敗: $1"; exit 1 }
if ! pgrep -qf "gt_view.py $S/gt_view"; then for k in 0 1 2; do nohup $PY $S/gt_view.py $S/gt_view $k/3 3 5 > $S/gt_view_$k.log 2>&1 < /dev/null & done; fi
while ps -axo command | grep -q "[g]t_view.py $S/gt_view"; do sleep 30; done
for k in 0 1 2; do grep -q GTVIEW_DONE $S/gt_view_$k.log || die "生成 $k"; done
setopt null_glob; n=$(ls $S/gt_view/*.npz | wc -l | tr -d ' '); echo "$(date +%H:%M) gt_view $n 枚 作れない $(grep -ac '作れない\|reset 失敗' $S/gt_view_?.log | tr '\n' ' ')"
[ $n -gt 3000 ] || die "枚数 $n"
until ( set -o noclobber; echo "gtview $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
caffeinate -i $PY $S/vlm_ft5.py Qwen/Qwen3.5-0.8B $S/ft19v_q08 --epochs 1 --lr 1e-4 --resume $S/ft13k_q08 --data $S/gt_view --replay $S/gt_pool,$S/gt_train,$S/gt_t3d,$S/gt_cover,$S/gt_cad,$S/gt_off --replay-n 1200 > $S/ft19v_q08.log 2>&1 < /dev/null
grep -q FT_DONE $S/ft19v_q08.log || die "学習 ft19v"
echo "$(date +%H:%M) ft19v: $(grep -a '学習の例' $S/ft19v_q08.log | cut -c1-80) $(grep -a 'step' $S/ft19v_q08.log | tail -1 | cut -c1-80)"
echo GTVIEW_CHAIN_DONE
