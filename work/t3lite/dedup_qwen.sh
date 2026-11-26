#!/bin/zsh
# 11/15 古い提出版の Qwen 焼き込み(t3sub_g と中身が同一と diff -rq で確認済み)をリンクに置き換える
cd ~/dev/PARC2026_pre || exit 1
for v in h x z f; do d=work/t3sub_$v/model_weights/qwen; [[ -d $d && ! -L $d ]] || continue
  diff -rq work/t3sub_g/model_weights/qwen $d > /dev/null || { echo "違う $d"; exit 1; }
  rm -rf $d && ln -s ../../t3sub_g/model_weights/qwen $d && echo "置換 $d"; done
d=work/t3sub_h/model_weights/qwen_fx
if [[ -d $d && ! -L $d ]]; then diff -rq work/t3sub_g/model_weights/qwen_fx $d > /dev/null || { echo "違う $d"; exit 1; }
  rm -rf $d && ln -s ../../t3sub_g/model_weights/qwen_fx $d && echo "置換 $d"; fi
