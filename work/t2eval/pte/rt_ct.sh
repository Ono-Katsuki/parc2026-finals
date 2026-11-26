#!/bin/zsh
# ★ 11/20 夜 接触で動かす家族(引き出し・皿を押す・つまみ・電子レンジ)の作り直しの試し。retime.py --contact(腕が指令より進まない区間も残す)で通るかを見る。
#   入力は T2 の梯子で通らなかった本(rt/t2d_failsrc)から家族ごとに 8 本。設定を順に 4 シャード並走で流し、家族ごとの成功を並べる。印 RT_CT_DONE
cd ~/dev/PARC2026_pre || exit 1; L=work/t2eval/.mac_busy; R=work/t2eval/pte/rt; PY=./venv/bin/python
until ( set -o noclobber; echo "rt_ct $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
$PY work/t2eval/pte/rt_fam.py pick $R/ct_src $R/t2d_failsrc 8 || exit 1
work/t2eval/pte/rt_pool2.sh ctA $R/ct_src --contact 0.7 | LC_ALL=C cut -c1-300
work/t2eval/pte/rt_pool2.sh ctB $R/ct_src --contact 0.7 --eps 0.06 --vmax 0.0125 | LC_ALL=C cut -c1-300
work/t2eval/pte/rt_pool2.sh ctC $R/ct_src --contact 0.85 --cpad 10 | LC_ALL=C cut -c1-300
$PY work/t2eval/pte/rt_fam.py ctA ctB ctC
echo "$(date +%H:%M) RT_CT_DONE"
