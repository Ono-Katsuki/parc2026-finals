#!/bin/bash
# ★ 11/21 Pod(POD_ID・RTX 4090): 什器の点の読み手(4 本目の Qwen)の 2 周目 ft24b。1 周目の終わり out/ft24a から、1 周目が見ていない全部重ねの画(種 11・12 = gt_fx_a11・gt_fx_a12)を主に続ける。
#   根拠(r3x 11/21 15:20): ft24a_s3000 は学習した画(a7 の抜き取り 165 枚)で A の誤差 中央 0.70cm、見ていない画(a11 の抜き取り 167 枚)で 1.04cm = 新しい画に伸びしろ。
#   手本: 新しい a11・a12 を全部 1 回ずつ + 忘れ止めに a7・a9 の半分(リンクで 2 枚に 1 枚)+ 丸めない画素の古い什器の例の 1/3。途中の版は 1,000 step ごと out/ft24b_s<step>(その都度 Mac へ持ち帰る)。
#   物差し: gt_fx_vho_x・gt_fx_a8ho・gt_fx_a14ho(どれも学習に入れない種)。始める前に ft24a を同じ 3 組で測る(比べの相手)。
#   1 周目(run8.sh a)が A_DONE を出すまで待つ(45 分で諦めて止まる)。Pod は Mac 側で成果物を取ってから消す(ここでは止めない)。
#   usage: nohup bash pod7/run9.sh b > out/run9_b.log 2>&1 &    段 = samp | b | ev <LoRA の dir> <名>     印 B_DONE
cd /root/p8 || exit 1; mkdir -p out; export HF_HOME=/root/hf PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
B=Qwen/Qwen3.5-0.8B; EV="gt_fx_vho_x gt_fx_a8ho gt_fx_a14ho"
ev() { python pod7/qv8.py $B "$1" out/qv_$2.json $EV 2>&1 | grep --line-buffered -E "^gt_|QV8_DONE|Error|Traceback" ; }
samp() { [ -d $2 ] || { mkdir -p $2; ls $1 | grep 'npz$' | awk "NR % $3 == 1" | while read f; do ln -s /root/p8/$1/$f $2/$f; done; }; echo "$2 $(ls $2 | grep -c 'npz$')"; }   # <元> <先> <k>: k 枚に 1 枚をリンクで抜く
case "$1" in
  samp|b)
    samp gt_fx_a7 gt_fx_a7h 2; samp gt_fx_a9 gt_fx_a9h 2; for d in gt_fx_v_x gt_fx_v2_x gt_fx_x gt_fx2_x; do samp $d ${d}3 3; done
    for d in gt_fx_a11 gt_fx_a12; do n=$(ls $d 2>/dev/null | grep -c 'npz$'); echo "$d $n"; [ "$n" -gt 3000 ] || { echo "★ 新しい手本が無い・少ない $d"; exit 1; }; done
    [ "$1" = samp ] && { echo SAMP_DONE; exit 0; }
    i=0; until grep -q "A_DONE" out/run8_a.log 2>/dev/null; do i=$((i + 1)); [ $i -gt 270 ] && { echo "★ 1 周目が終わらない(45 分待った)"; exit 1; }; sleep 10; done
    [ -f out/ft24a/adapter_model.safetensors ] || { echo "★ ft24a が無い"; exit 1; }; date "+%H:%M:%S 1 周目の終わりを確認"
    ev out/ft24a ft24a_x
    python pod7/ft8.py $B out/ft24b --resume out/ft24a --data gt_fx_a11,gt_fx_a12,gt_fx_a7h,gt_fx_a9h,gt_fx_v_x3,gt_fx_v2_x3,gt_fx_x3,gt_fx2_x3 --epochs 1 --lr 1e-4 --ckpt-every 1000 2>&1 | grep --line-buffered -E "学習の例|例:|重みの型|step [0-9]*00/|FT_DONE|Error|Traceback"
    [ -f out/ft24b/adapter_model.safetensors ] || { echo "★ LoRA が無い"; exit 1; }; ev out/ft24b ft24b; date "+%H:%M:%S"; echo B_DONE ;;
  ev) [ -f "$2/adapter_model.safetensors" ] || { echo "★ LoRA が無い $2"; exit 1; }; ev "$2" "$3"; echo EV_DONE ;;
esac
