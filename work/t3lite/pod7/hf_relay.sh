#!/bin/zsh
# ★ 11/21 Mac の手本の置き場 work/t3lite/<名> を、HF(私設 katsukiono/parc2026-box:runs/pod1121/relay/<名>.tar)経由で T3 の Pod(POD_ID)の /root/p8/<名> へ送る。
#   Mac → Pod の直通の上りは 5KB/s(11/21 15:10 実測 1.5MB に 322 秒)、中継に使っていた T2 の Pod は消した(relay_up.sh は使えない)。
#   Pod には HF のトークンを置かない: Mac で「そのファイルだけ・短時間で切れる」署名つき URL を取り(hf_signed.py)、ssh の引数で Pod の curl に渡す。URL は画面・ログに出さない。
#   送った後に大きさと npz の枚数を Mac と突き合わせる。HF の tar は手本の控えとして残す。usage: hf_relay.sh <名 例 gt_fx_a12>   印 HF_RELAY_DONE
set -uo pipefail; cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; P=$S/pod7
N=$1; [ -d $S/$N ] || { echo "★ 置き場が無い $N"; exit 1; }
SC=/tmp/scratchpad; O=$(cat $SC/sshopt); T=$SC/relay_$N.tar
R=katsukiono/parc2026-box; RP=runs/pod1121/relay/$N.tar
n0=$(ls $S/$N | grep -c 'npz$'); date "+%H:%M:%S 始め $N $n0 枚"
( cd $S && COPYFILE_DISABLE=1 tar cf $T $N ) || { echo "★ tar 失敗"; exit 1; }
sz=$(stat -f %z $T)
./venv/bin/python $P/hf_put1.py $R main $T $RP 2>&1 | grep -a "HF_PUT_DONE" || { echo "★ HF へ上げられない"; rm -f $T; exit 1; }
rm -f $T; date "+%H:%M:%S HF_UP_DONE $sz バイト"
U=$(./venv/bin/python $P/hf_signed.py $R main $RP) || { echo "★ URL が取れない"; exit 1; }
n1=$(ssh ${=O} -o ConnectTimeout=15 -p 13674 root@POD_IP "cd /root/p8 && curl -sL --fail -o $N.tar '$U' && [ \$(stat -c %s $N.tar) = $sz ] && tar xf $N.tar --no-same-owner && rm -f $N.tar && ls $N | grep -c 'npz\$'" 2>/dev/null)
[ "$n0" = "${n1:-}" ] || { echo "★ 枚数が合わない Mac $n0 Pod ${n1:-なし}"; exit 1; }
date "+%H:%M:%S HF_RELAY_DONE $N $n1 枚"
