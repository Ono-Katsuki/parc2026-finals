#!/bin/zsh
# ★ 11/18 先生の強い版の試し(物差しの成功を 3 本おき = 104 本・sim 1 本ずつ直列)。ft21 のチェーンが終わってから。
#   s0 = 今の版 / s1 = 掴みの前後を短く残す(前 6・後 4)/ s2 = 弧を低く(折れ線 6cm)/ s3 = 両方。印 RT_SWEEP_DONE
cd ~/dev/PARC2026_pre || exit 1; R=work/t2eval/pte/rt; S=work/t2eval/res_r3t2m4c41000
until grep -q "FT21_DONE\|失敗" work/t3lite/ft21.out 2>/dev/null; do sleep 60; done
go() { n=$1; shift; ./venv/bin/python work/t2eval/pte/retime.py $n $S --stride 3 $@ | tail -2 | head -1; work/t2eval/pte/rt_replay.sh $n; }
go s0; go s1 --pre 6 --post 4; go s2 --eps 0.06; go s3 --pre 6 --post 4 --eps 0.06
./venv/bin/python work/t2eval/pte/terms3.py s0=$R/s0/out s1=$R/s1/out s2=$R/s2/out s3=$R/s3/out | tail -4
echo "$(date +%H:%M) RT_SWEEP_DONE"
