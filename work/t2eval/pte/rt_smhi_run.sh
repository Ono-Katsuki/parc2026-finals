#!/bin/zsh
# ★ 11/20 均す鎖の後段(強い σ)。前の段で「成功したが行動の 3 階差分が元より大きくて採れなかった」本だけを、強い σ で均して開ループで再生する(rt_smhi.py)。採る線は同じ。
#   ロックは取らない(鎖の段 B・C と並走させる前提。sim は合計 8 本まで = 画像なしで 1 本 約 1.2GB)。走っている鎖・rt_smooth.py には触らない。
#   usage: nohup rt_smhi_run.sh <t1|t2> <頭の名前> <シャード数> "<段:σ> ..." <前の段の名前(, 区切り)> > rt/<頭>.smhi 2>&1 &
#          例: rt_smhi_run.sh t1 t1L 2 "D:4.5 E:5.5" t1LpA0,t1LpA1,...   出力 rt/<頭>p{D,E}{0..}   印 RT_SMHI_RUN_DONE
#   後で: rt_smooth.py list rt/<頭>_take.json <全部の段の名前>(先に挙げた名前の採れた本が優先)
cd ~/dev/PARC2026_pre || exit 1; T=$1; P=$2; NS=$3; STG=(${=4}); FROM=$5; R=work/t2eval/pte/rt; PY=./venv/bin/python; export RT_SET=$T PARC_NO_IMG=1
all=$FROM
for st in $STG; do
  g=${st%%:*}; sg=${st##*:}; cur=(); J=()
  for k in {0..$((NS-1))}; do
    n=${P}p$g$k; cur+=($n)
    $PY work/t2eval/pte/rt_smhi.py $n --sigma $sg --from $all --stride $NS --offset $k | LC_ALL=C cut -c1-300 || exit 1
  done
  for n in $cur; do [ "$(grep -c . $R/$n/$n.txt)" -ge 1 ] || continue; work/t2eval/pte/rt_replay.sh $n > $R/$n.out 2>&1 < /dev/null & J+=($!); done
  for p in $J; do wait $p; done
  echo "$(date +%H:%M) 段 $g σ$sg: $(cat $R/${P}p$g?.out 2>/dev/null | grep -a RT_REPLAY_DONE | tr '\n' ' ')"
  $PY work/t2eval/pte/rt_smooth.py cmp $cur | head -1
  all=$all,${(j:,:)cur}
done
echo "$(date +%H:%M) RT_SMHI_RUN_DONE $P"
