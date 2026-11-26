#!/bin/zsh
# ★ 11/20 夜 接触の家族の試しの続き: 再生の末尾の寄せ(collect_dpo.py の PARC_REPLAY_HOLD。行動列が尽きても done でなければ最後の手先へ寄せ続ける・元の長さは超えない)。
#   同じ 72 本(rt/ct_src)で、接触を残す版と残さない版の両方に付けて比べる。印 RT_CT2_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; R=work/t2eval/pte/rt; PY=./venv/bin/python
until ( set -o noclobber; echo "rt_ct2 $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
export PARC_REPLAY_HOLD=80
work/t2eval/pte/rt_pool2.sh ctD $R/ct_src --contact 0.7 | LC_ALL=C cut -c1-300
work/t2eval/pte/rt_pool2.sh ctE $R/ct_src | LC_ALL=C cut -c1-300
work/t2eval/pte/rt_pool2.sh ctF $R/ct_src --contact 0.7 --eps 0.06 --vmax 0.0125 | LC_ALL=C cut -c1-300
$PY work/t2eval/pte/rt_fam.py ctA ctD ctE ctF
echo "$(date +%H:%M) RT_CT2_DONE"
