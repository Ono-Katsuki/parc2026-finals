#!/bin/bash
# ★ 11/20 Pod(RTX 4090)で Qwen3.5-0.8B の点の LoRA を全重ねの画で続きから学習 → c7_ho(全重ね・学習外の init)・gt_u40(摂動なし)・gt_view_ho で元(ft22v)と比べる。
#   置き場: /workspace/p7(Mac から tar を展開: c7_all・c7_ho・gt_*・ft22v_q08・pod7)。出力は /workspace/p7/out。印は out/run7.log の RUN7_DONE。Pod は Mac 側で成果物を取ってから止める(ここでは止めない)。
#   usage: nohup bash pod7/run7.sh <段> > out/run7_<段>.log 2>&1 &    段 = setup | base | bench | a | b | c
cd /workspace/p7 || exit 1; mkdir -p out; export HF_HOME=/workspace/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
B=Qwen/Qwen3.5-0.8B; RP=gt_view,gt_view2,gt_view3,gt_view_nz,gt_pool,gt_train,gt_cover; EV="c7_ho gt_u40 gt_view_ho"
ev() { python pod7/qv7.py $B "$1" out/qv_$2.json $EV 2>&1 | grep -E "^c7_|^gt_|QV7_DONE|Error|Traceback" ; }
case "$1" in
  setup)
    pip install -q --break-system-packages transformers==5.5.4 peft==0.21.2 pillow 2>&1 | tail -2
    python -c "
import torch, transformers, peft; print('torch', torch.__version__, torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'peft', peft.__version__)
from transformers import AutoModelForImageTextToText, AutoProcessor
AutoProcessor.from_pretrained('$B'); AutoModelForImageTextToText.from_pretrained('$B'); print('MODEL_OK')" 2>&1 | tail -3
    for d in c7_all c7_ho $(echo $RP | tr ',' ' ') gt_u40 gt_view_ho; do echo "$d $(ls $d | grep -c npz)"; done; ls ft22v_q08; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; df -BG /workspace | tail -1; echo SETUP_DONE ;;
  base) ev ft22v_q08 ft22v; echo BASE_DONE ;;
  bench) python pod7/ft7.py $B out/bench --resume ft22v_q08 --data c7_all --max-steps 20 2>&1 | grep -E "学習の例|重みの型|step |FT_DONE|Error|Traceback"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; echo BENCH_DONE ;;
  a) python pod7/ft7.py $B out/ft23a --resume ft22v_q08 --data c7_all,$RP --epochs 1 --lr 1e-4 2>&1 | grep -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
     [ -f out/ft23a/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }; ev out/ft23a ft23a; echo A_DONE ;;
  b) python pod7/ft7.py $B out/ft23b --resume ft22v_q08 --data c7_all,$RP --epochs 2 --lr 1e-4 2>&1 | grep -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
     [ -f out/ft23b/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }; ev out/ft23b ft23b; echo B_DONE ;;
  c) python pod7/ft7.py $B out/ft23c --resume ft22v_q08 --data c7_all,$RP --epochs 3 --lr 2e-4 2>&1 | grep -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
     [ -f out/ft23c/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }; ev out/ft23c ft23c; echo C_DONE ;;
esac
