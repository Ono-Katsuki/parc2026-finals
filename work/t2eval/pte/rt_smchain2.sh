#!/bin/zsh
# ★ 11/20 夜 作り直した手本(梯子 rt_ladder.sh の対の一覧 pairs.json / pairs_t1.json)を均す鎖。RT_NS(既定 6)シャード並走(追従なしの再生・方策なし・画像なし = 行動列だけ。画像は EGL の機械で撮り直す: rt_smooth.py export)。
#   段 A σ3.5 → 採れなかった本だけ 段 B σ3.0 → 採れなかった本だけ 段 C σ2.5。採る本 = 再生で成功・衝突なし・行動の 3 階差分が元以下(rt_smooth.py の take。閾値は緩めない)。
#   11/20 の試し(T2 の 120 対): σ3.5 で 80 本(67%)・σ3.0 で 75・σ2.5 で 40 → 強い順に試す。
#   usage: nohup rt_smchain.sh <t1|t2> <頭の名前> > rt/<頭の名前>.smchain 2>&1 &   出力 rt/<頭の名前>s{A,B,C}{0..5}・採る本の一覧 rt/<頭の名前>_take.json   印 RT_SMCHAIN_DONE
cd ~/dev/PARC2026_pre || exit 1; T=$1; P=$2; L=work/t2eval/.mac_busy; R=work/t2eval/pte/rt; PY=./venv/bin/python; export RT_SET=$T; NS=${RT_NS:-6}   # シャード数
export PARC_NO_IMG=1
until ( set -o noclobber; echo "rt_smchain $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
prev=(); all=()
for st in A:3.5 B:3.0 C:2.5; do
  g=${st%%:*}; sg=${st##*:}; cur=(); J=()
  for k in {0..$((NS-1))}; do
    n=${P}${RT_SMTAG:-p}$g$k; cur+=($n)
    if [ ${#prev} = 0 ]; then $PY work/t2eval/pte/rt_smooth.py make $n --sigma $sg --pad ${RT_SMPAD:-15} --stride $NS --offset $k | LC_ALL=C cut -c1-260 || exit 1
    else $PY work/t2eval/pte/rt_smooth.py make $n --sigma $sg --pad ${RT_SMPAD:-15} --stride $NS --offset $k --skip $prev | LC_ALL=C cut -c1-260 || exit 1; fi
  done
  for n in $cur; do [ "$(grep -c . $R/$n/$n.txt)" -ge 1 ] || continue; work/t2eval/pte/rt_replay.sh $n > $R/$n.out 2>&1 < /dev/null & J+=($!); done
  for p in $J; do wait $p; done
  echo "$(date +%H:%M) 段 $g σ$sg: $(cat $R/${P}${RT_SMTAG:-p}$g?.out 2>/dev/null | grep -a RT_REPLAY_DONE | tr '\n' ' ')"
  prev+=($cur); all+=($cur)
  $PY work/t2eval/pte/rt_smooth.py cmp $all | head -3
done
$PY work/t2eval/pte/rt_smooth.py cmp $all
$PY work/t2eval/pte/rt_smooth.py list $R/${P}_take.json $all
echo "$(date +%H:%M) RT_SMCHAIN_DONE $P"
