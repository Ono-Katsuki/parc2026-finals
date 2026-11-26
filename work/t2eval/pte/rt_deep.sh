#!/bin/zsh
# ★ 11/20 夜 作り直しを深くする試し(ユーザーの指示)。rt_sweep.sh と同じ 101 本(π r3t2m4 41k の memG 成功を 3 本おき)。
#   s4 = 弧を浅く(折れ線 6cm)+ 巡航 1.2cm / s5 = 折れ線 10cm(巡航 1.1cm のまま)/ s6 = 折れ線 6cm + 巡航 1.25cm(腕の上限 1.3cm の手前)。
#   比べる相手は 11/18 の s0(今の版)・s2(折れ線 6cm)。sim 3 本並走・方策なし。Mac の重い仕事の鍵を待って取る。印 RT_DEEP_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; R=work/t2eval/pte/rt; S=work/t2eval/res_r3t2m4c41000
until ( set -o noclobber; echo "rt_deep $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
go() { n=$1; shift; ./venv/bin/python work/t2eval/pte/retime.py $n $S --stride 3 $@ | tail -2 | head -1; work/t2eval/pte/rt_replay.sh $n; }
go s4 --eps 0.06 --vmax 0.012 > $R/s4.go 2>&1 < /dev/null &
go s5 --eps 0.10 > $R/s5.go 2>&1 < /dev/null &
go s6 --eps 0.06 --vmax 0.0125 > $R/s6.go 2>&1 < /dev/null &
wait
cat $R/s4.go $R/s5.go $R/s6.go
./venv/bin/python work/t2eval/pte/terms3.py base=$S s0=$R/s0/out s2=$R/s2/out s4=$R/s4/out s5=$R/s5/out s6=$R/s6/out | tail -6
echo "$(date +%H:%M) RT_DEEP_DONE"
