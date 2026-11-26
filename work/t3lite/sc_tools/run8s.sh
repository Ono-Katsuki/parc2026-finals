#!/bin/bash
# ★ 11/20 09:00 Jev 化 2 の学習量の確かめ(ユーザーの指示): 取り置いた特徴 out/j8b で頭だけ学習し直す。層 18。
#   f25 / f50 = 学習の画を 1/4・1/2 に(step 数は同じ)→ 画の量で伸びているか。e120 = 周を 3 倍。d384 = 頭の幅 3 倍・周 2 倍。確かめの画に通しの最初の画(e2_*)も足す。印 J8S_DONE
cd /workspace/p7 || exit 1; export PYTHONUNBUFFERED=1; cp -n out/j8e/ev_e2_* out/j8b/
run() { python pod7/jev8.py head out/j8b --layers 18 --tag _$1 ${@:2} 2>&1 | grep --line-buffered -E "学習|層|JEV8_DONE|Error|Traceback" > out/run8s_$1.log; }
run f25 --frac 0.25 & run f50 --frac 0.5 & run e120 --epochs 120 & run d384 --d 384 --epochs 80 & wait
echo J8S_DONE
