#!/bin/zsh
# ★ 11/21 測定専用の写しを作る: 提出の形の置き場 <元> のサーバをそのまま写し、重みは同じリンク、頭(head.pt)だけ <頭> に差し替える。zip にしない。
#   usage: mk_hn.sh <元の置き場> <新しい置き場> <頭の pt>
cd ~/dev/PARC2026_pre || exit 1; a=$1; b=$2; h=$3
[ -f $a/policy_server.py ] && [ -d $a/model_weights ] && [ ! -L $a/model_weights ] || { echo "★ 元の置き場が違う $a"; exit 1; }
[ -e $b ] && { echo "★ もうある $b"; exit 1; }; [ -f $h ] || { echo "★ 頭が無い $h"; exit 1; }
mkdir -p $b/model_weights; cp $a/policy_server.py $a/requirements.txt $b/
for f in $a/model_weights/*; do n=${f:t}; if [ $n = head.pt ]; then ln -s $PWD/$h $b/model_weights/head.pt; else ln -s "$(readlink $f)" $b/model_weights/$n; fi; done
[ "$(ls $a/model_weights | wc -l)" = "$(ls $b/model_weights | wc -l)" ] || { echo "★ 重みの数が合わない"; exit 1; }
cmp -s $a/policy_server.py $b/policy_server.py || { echo "★ サーバが違う"; exit 1; }
for f in $b/model_weights/*; do [ -e $f ] || { echo "★ 切れたリンク $f"; exit 1; }; done
echo "MK_HN_DONE $b (head → $(readlink $b/model_weights/head.pt))"
