#!/bin/bash
# ★ 11/21 夜 Pod(A40)で、聞き直しの読み手(qwen_req = ft18r)を、通しの全部重ねと同じ作りの「1 つ離した後」の画(gt_req_p 1,349 枚)で続きから教える(backlog #1)。
#   配合: gt_req_p × 2 + 古い摂動なしの gt_req(256)+ 忘れ止め gt_req_rp400(qft18.sh と同じ選び方の 400 枚)・1 周・LR 1e-4・accum 4(ft7.py = 物の点の読み手と同じ台本)。
#   物差し: gt_req_p_ho(配布の 2 マグ init 0〜9・種 701・全部重ね・学習に入れない 57 枚)を qv7.py で。元(ft18r)と比べる。
#   置き場 /root/p9(コンテナの手元)。Pod は Mac 側で LoRA を取ってから消す(ここでは止めない)。
#   usage: nohup bash pod7/run9r.sh <段> > out/run9r_<段>.log 2>&1 &   段 = setup | base | a
cd /root/p9 || exit 1; mkdir -p out; export HF_HOME=/root/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
B=Qwen/Qwen3.5-0.8B; EV="gt_req_p_ho"
ev() { python pod7/qv7.py $B "$1" out/qv_$2.json $EV 2>&1 | grep --line-buffered -E "^gt_|QV7_DONE|Error|Traceback" ; }
case "$1" in
  setup)
    pip install -q --break-system-packages transformers==5.5.4 peft==0.21.2 pillow 2>&1 | tail -2
    python -c "
import torch, transformers, peft; print('torch', torch.__version__, torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'peft', peft.__version__)
from transformers import AutoModelForImageTextToText, AutoProcessor
AutoProcessor.from_pretrained('$B'); AutoModelForImageTextToText.from_pretrained('$B'); print('MODEL_OK')" 2>&1 | tail -3
    for d in gt_req_p gt_req gt_req_rp400 gt_req_p_ho; do echo "$d $(ls $d | grep -c 'npz$')"; done; ls ft18r_q08; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader; df -BG /root | tail -1; echo SETUP_DONE ;;
  base) ev ft18r_q08 ft18r; echo BASE_DONE ;;
  a) [ "$(ls gt_req_p | grep -c 'npz$')" = 1349 ] || { echo "★ gt_req_p が 1349 枚でない"; exit 1; }
     python pod7/ft7.py $B out/ft25r --resume ft18r_q08 --data gt_req_p,gt_req_p/,gt_req,gt_req_rp400 --epochs 1 --lr 1e-4 2>&1 | grep --line-buffered -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
     [ -f out/ft25r/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }; ev out/ft25r ft25r; echo A_DONE ;;
esac
