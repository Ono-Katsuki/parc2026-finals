#!/bin/zsh
# ★ 11/20 夜 手本の作り直しを本ごとに「攻めた設定から順に」試す(梯子)。ユーザーの指示
#   段 a(いちばん攻めた設定)→ 再生が通らなかった本だけ段 b → 通らなかった本だけ段 c → …。どの段も採るのは 追従つき再生で成功・衝突なし の本だけ(閾値は緩めない)。
#   各段は RT_NS(既定 6)シャード並走(rt_pool3.sh = retime.py + rt_replay.sh)。最後に対の一覧(rt_smooth.py pairs。同じ本は先の段を優先)。Mac の重い仕事の鍵を待って取る。
#   usage: rt_ladder.sh <t1|t2> <頭の名前> <手本の dir> '<段 a の引数>' '<段 b の引数>' ...(段は a から順に何段でも。空の '' は retime.py の既定)     印 RT_LADDER_DONE(出力は呼ぶ側で rt/<頭の名前>.ladder へ)
#   段の引数に --contact 0.7 を入れると、接触で動かす区間(引き出し・皿押し・つまみ)も残す。呼ぶ側で PARC_REPLAY_HOLD=N を付けると、行動列が尽きた後も最後の手先へ寄せ続ける(元の長さは超えない)。
#   11/20 の試し(T2 の 101 本): a '--eps 0.06 --vmax 0.0125' 60 本 → b '--eps 0.06' +5 → c '' +3 → d '--pre 6 --post 4' +7 → e '--eps 0.10' +4 = 79 本前後(従来の 2 段は 65)
cd ~/dev/PARC2026_pre || exit 1; T=$1; P=$2; S=$3; shift 3; L=work/t2eval/.mac_busy; R=work/t2eval/pte/rt; PY=./venv/bin/python; NS=${RT_NS:-6}   # シャード数(RT_NS で変える)
[ -d $S ] || { echo "★ 手本の dir が無い $S"; exit 1; }; [ $# -ge 1 ] || { echo "★ 段が無い"; exit 1; }
until ( set -o noclobber; echo "rt_ladder $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
export PARC_NO_IMG=1   # ★ 梯子の再生は成否と行動列だけ使う(画像は均した後の再生か EGL の機械で撮る)→ 出力が 1 本 0.6MB → 数十 KB
echo "$(date +%H:%M) 梯子 $P($T)・末尾の寄せ PARC_REPLAY_HOLD=${PARC_REPLAY_HOLD:-0}・画像なし"
src=$S; all=(); gs=(a b c d e f g h); i=0
for A in "$@"; do
  i=$((i+1)); g=$gs[$i]; X=(${=A})
  n=$(ls $src | grep -c 'npz$'); [ $n -ge 8 ] || { echo "$(date +%H:%M) 段 $g: 残り $n 本 → ここで止める"; break; }
  echo "$(date +%H:%M) 段 $g: $n 本・引数 [$X]"
  work/t2eval/pte/rt_pool3.sh $NS ${P}$g $src $X | LC_ALL=C cut -c1-400
  cur=(); for k in {0..$((NS-1))}; do cur+=(${P}${g}$k); done; all+=($cur)
  RT_SET=$T $PY work/t2eval/pte/rt_smooth.py fail $R/${P}_f$g $src $cur || { echo "★ 失敗の集め直しが落ちた"; exit 1; }
  src=$R/${P}_f$g
done
RT_SET=$T $PY work/t2eval/pte/rt_smooth.py pairs $all
echo "$(date +%H:%M) RT_LADDER_DONE $P"
