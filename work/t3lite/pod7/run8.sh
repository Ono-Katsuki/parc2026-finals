#!/bin/bash
# ★ 11/21 Pod(RTX 4090)で、什器の点の読み手(4 本目の Qwen)を、通しの全部重ねと同じ作りの画(gt_fx_a7・gt_fx_a9)で ft23k から続けて教える。
#   根拠(r3x 11/21 11:40): 什器の全部重ねは点の精度だけが足りない(ft23k で A の誤差 中央 3.5cm・成功は 2cm 未満)。
#   置き場: /root/p8(コンテナの手元のディスク。この Pod の /workspace はネットワーク越しの mfs なので使わない。Mac から tar を展開: gt_fx_a7・gt_fx_a9・gt_fx_{v,v2,,2}_x・gt_fx_vho_x・gt_fx_a8ho・ft23k_q08・pod7)。出力は /root/p8/out(途中の版はその都度 Mac へ持ち帰る)。
#   Pod は Mac 側で成果物を取ってから止める(ここでは止めない)。
#   手本: 全部重ね(a7・a9)を 2 回 + 丸めない画素へ付け直した古い什器の例を 1 回。向かう先 B は画面の端で切らない(ft8.py)。途中の版を 1,000 step ごとに out/ft24a_s<step> へ残す。
#   物差し: gt_fx_vho_x(11/19 の学習外・自前の組み合わせ)と gt_fx_a8ho(通しと同じ作りの全部重ね・学習に入れない種 8)。
#   usage: nohup bash pod7/run8.sh <段> > out/run8_<段>.log 2>&1 &    段 = setup | base | bench | a | ev <LoRA の dir> <名>
cd /root/p8 || exit 1; mkdir -p out; export HF_HOME=/root/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
B=Qwen/Qwen3.5-0.8B; NEW=gt_fx_a7,gt_fx_a9; OLD=gt_fx_v_x,gt_fx_v2_x,gt_fx_x,gt_fx2_x; EV="gt_fx_vho_x gt_fx_a8ho"
ev() { python pod7/qv8.py $B "$1" out/qv_$2.json $EV 2>&1 | grep --line-buffered -E "^gt_|QV8_DONE|Error|Traceback" ; }
case "$1" in
  setup)
    pip install -q --break-system-packages transformers==5.5.4 peft==0.21.2 pillow 2>&1 | tail -2
    python -c "
import torch, transformers, peft; print('torch', torch.__version__, torch.cuda.get_device_name(0), 'transformers', transformers.__version__, 'peft', peft.__version__)
from transformers import AutoModelForImageTextToText, AutoProcessor
AutoProcessor.from_pretrained('$B'); AutoModelForImageTextToText.from_pretrained('$B'); print('MODEL_OK')" 2>&1 | tail -3
    for d in $(echo $NEW,$OLD | tr ',' ' ') $EV; do echo "$d $(ls $d 2>/dev/null | grep -c 'npz$')"; done; ls ft23k_q08; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader; df -BG /root | tail -1; echo SETUP_DONE ;;
  base) ev ft23k_q08 ft23k; echo BASE_DONE ;;
  bench) python pod7/ft8.py $B out/bench --resume ft23k_q08 --data gt_fx_a7 --max-steps 20 2>&1 | grep --line-buffered -E "学習の例|重みの型|step |FT_DONE|Error|Traceback"; nvidia-smi --query-gpu=memory.used --format=csv,noheader; echo BENCH_DONE ;;
  a) for d in $(echo $NEW,$OLD | tr ',' ' '); do [ "$(ls $d 2>/dev/null | grep -c 'npz$')" -gt 300 ] || { echo "★ 手本が無い・少ない $d"; exit 1; }; done
     python pod7/ft8.py $B out/ft24a --resume ft23k_q08 --data $NEW,$NEW,$OLD --epochs 1 --lr 1e-4 --ckpt-every 1000 2>&1 | grep --line-buffered -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
     [ -f out/ft24a/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }; ev out/ft24a ft24a; echo A_DONE ;;
  ev) [ -f "$2/adapter_model.safetensors" ] || { echo "★ LoRA が無い $2"; exit 1; }; ev "$2" "$3"; echo EV_DONE ;;
esac
