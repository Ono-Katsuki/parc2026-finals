#!/bin/zsh
# ★ 11/20 作り直した T2 の手本を均す試し: 同じ 120 本を σ 3.5 / 3.0 / 2.5 で均して、追従なしで再生(sim 3 本並走・方策なし)。
#   Mac の重い仕事の鍵(work/t2eval/.mac_busy)を待って取る。usage: nohup rt_smt.sh <名前 ...> > rt/smt.out 2>&1 &   印 RT_SMT_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; R=work/t2eval/pte/rt
until ( set -o noclobber; echo "rt_smt $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for n in $@; do work/t2eval/pte/rt_replay.sh $n > $R/$n.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
for n in $@; do echo "== $n: $(cat $R/$n.out)"; ./venv/bin/python work/t2eval/pte/rt_smooth.py cmp $n; done
echo "$(date +%H:%M) RT_SMT_DONE"
