#!/bin/zsh
# ★ 11/21 収集専用: 2 つ運ぶ課題の「1 つ離した後」の画面を、通しの全部重ね(--cond-hard = 照明/背景 + カメラ + ノイズ)と同じ作りの絵で集める(backlog #1)。
#   聞き直しの読み手 qwen_req は配布の 2 マグ課題の摂動なし 256 枚(gt_req)しか知らず、全重ねでは掴む点が散る(off951 の 2 マグ 0/10)→ 教え直す手本の画づくり。
#   やり方: 提出の形 kzs15s(聞き直し無し・Qwen 3 本)を env なしで起動し、eval_t3_policy.py の収集専用の口 PARC_T3_REQDUMP で、離してから 1・4・8・14・22 step 後の画面と
#   「採点の述語でまだ満たしていない最初の組」の物・置き先(本当の位置)を gt_req と同じ形で書く。課題・init・観察対象は req_set.py が作った work/t3lite/req_set/。
#   種は学習(0〜499)・測る側(900・951・952)と重ねない(601 から)。配布の 2 マグの init 0〜9 と _h の init は測る側なので使わない。
#   usage: req_col.sh <出力の置き場の名 例 gt_req_p> "<種 例 601 602 603>" ["<組 既定 off u55t pool rnd>"] [<各組の先頭 K 本だけ = 試し>]
#   Mac の錠 work/t2eval/.mac_busy を自分で取る(2 シャードの通しと重ねない)。済んだ 組×種 は飛ばす(fxh/reqc_<組>_s<種>.json があれば)。印 REQCOL_DONE
cd ~/dev/PARC2026_pre || exit 1; OUT=$1; SEEDS=(${=2}); SETS=(${=${3:-off u55t pool rnd}}); K=${4:-0}; S=work/t3lite; R=$S/req_set; L=work/t2eval/.mac_busy; D=work/t3sub_kzs15s; PT=9181
[ -d $D/model_weights ] || { echo "★ サーバの置き場が無い $D"; exit 1; }
for sd in $SEEDS; do { [ $sd -ge 600 ] && [ $sd -le 899 ]; } || { echo "★ 種 $sd は使わない(600〜899 だけ。学習 0〜499・測る側 900・951・952 と重ねない)"; exit 1; }; done
for st in $SETS; do [ -s $R/watch_$st.txt ] && [ -d $R/bddl_$st ] && [ -d $R/init_$st ] || { echo "★ 組が無い $st(req_set.py を先に)"; exit 1; }; done
until ( set -o noclobber; echo "req_col $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
mkdir -p $S/$OUT; echo "$(date +%H:%M) req_col 出力 $S/$OUT 種 $SEEDS 組 $SETS 先頭 [$K]"
for sd in $SEEDS; do for st in $SETS; do
  T=reqc_${OUT}_${st}_s$sd; [ -e $S/fxh/$T.json ] && { echo "  済み $T"; continue; }
  W=$R/watch_$st.txt; if [ $K -gt 0 ]; then W=$S/fxh/$T.watch; head -$K $R/watch_$st.txt > $W; fi
  N=$(awk -F'\t' '{ if ($2 + 1 > m) m = $2 + 1 } END { print m }' $W); n0=$(find $S/$OUT -name "*_s${sd}_*.npz" | wc -l | tr -d ' ')
  df -k ~ | tail -1 | awk '{ if ($4 / 1048576 < 4) { print "★ ディスクの空きが 4GB 未満"; exit 1 } }' || exit 1
  PARC_T3_REQDUMP=$PWD/$S/$OUT XENV="" EXTRA="--cond-hard --cond-seed $sd --watch-file $W" $S/e2eqx.sh $T $D $R/bddl_$st $R/init_$st $N $PT > $S/fxh/$T.out 2>&1 < /dev/null
  grep -aq "E2EQ_DONE" $S/fxh/$T.out || { echo "★ 通しが終わらない $T"; tail -3 $S/fxh/$T.out | LC_ALL=C cut -c1-200; exit 1; }
  n1=$(find $S/$OUT -name "*_s${sd}_*.npz" | wc -l | tr -d ' ')
  echo "$(date +%H:%M) $T: $(grep -a '合計' $S/fxh/$T.out | tr '\n' ' ') 本数 $(grep -c . $W) 画面 +$((n1 - n0))(この種の計 $n1)"; sleep 15
done; done
echo "REQCOL_DONE 画面の計 $(find $S/$OUT -name '*.npz' | wc -l | tr -d ' ')"
