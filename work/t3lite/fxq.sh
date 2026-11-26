#!/bin/zsh
# ★ 11/21 測定専用: 教え直した什器の点の読み手(Pod から持ち帰った LoRA work/t3lite/pod7/w8/<名>)を焼き込み → 記録の口つきの測定用の写しを作り → 什器の通しを回す。列 qrun.sh の 1 段として使う。
#   usage: fxq.sh <LoRA の名 例 ft24a_s1000> <測定の頭 例 fxl24s1> "<組: fx fx951 fx952>"
#   焼き込み work/t3lite/bake_<名>(1.6GB。負けた版は台帳に書いて消す・LoRA は残す)・写し work/t3sub_kzs15_<頭>(zip にしない)。
#   相手: fxl23_fx(18/24)・fxl23_fx951(5/24)・fxl23_fx952(5/24)= 同じ写しの 4 本目が ft23k の版。読むのは fx_read.py <頭>_<組> --rows と pairwl.py。印 ZF6_DONE(zf6.sh = 組を順に回す版。Qwen 4 本のサーバを 2 つ並べると Mac のスワップがあふれる)
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; N=$1; H=$2; SETS=$3
[ -f $S/pod7/w8/$N/adapter_model.safetensors ] || { echo "★ LoRA が無い $N"; exit 1; }
df -k ~ | tail -1 | awk '{ if ($4 / 1048576 < 3.5) { print "★ ディスクの空きが 3.5GB 未満"; exit 1 } }' || exit 1
if [ ! -e $S/bake_$N/model.safetensors ]; then ./venv/bin/python $S/bake_q.py $S/pod7/w8/$N $PWD/$S/bake_$N 2>&1 | grep -a "BAKE_DONE" || { echo "★ 焼き込み失敗"; exit 1; }; fi
if [ ! -e work/t3sub_kzs15_$H ]; then ./venv/bin/python $S/fxl_patch.py work/t3sub_kzs15s work/t3sub_kzs15_$H $S/bake_$N || { echo "★ 写し失敗"; exit 1; }; fi
[ "${$(echo work/t3sub_kzs15_$H/model_weights/qwen_fx2):A}" = "$PWD/$S/bake_$N" ] || { echo "★ 写しの 4 本目が bake_$N でない"; exit 1; }
$S/zf6.sh $H "T3_FLOG=$PWD/$S/fxh/${H}_flog" "$SETS" work/t3sub_kzs15_$H
