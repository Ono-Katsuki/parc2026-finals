#!/bin/zsh
# ★ 11/19 17:00 視点だけ(40/60)で落ちる本の、段ごとの点のずれを記録する(Qwen の見当 → 遠目の補正器 → 手首の補正器。真値は結果 json の obj0/tgt0)。
#   t3sub_s6l = s6 + T3_SLOG の記録(測定専用・提出しない)。記録は新しい名前 fxh/s6l_view_{0,1}.slog。印 SLOG_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy; B="--meta work/t3_train/BENCH.json"
until grep -q NOREQ_DONE $S/noreq.out 2>/dev/null; do sleep 30; done
until ( set -o noclobber; echo "slog $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f $L" EXIT
P=(); for k in 0 1; do
  XENV="T3_CAMNET=1 T3_SLOG=$PWD/$S/fxh/s6l_view_$k.slog" VIS_ONLY=view EXTRA="$B --cond-hard --cond-seed 951" $S/e2eqx.sh s6l_view_$k work/t3sub_s6l work/t3sub/cs_$k work/t3_gtr_init_h 2 $((9007+k)) > $S/fxh/s6l_view_$k.out 2>&1 < /dev/null & P+=($!); done; for p in $P; do wait $p; done
echo "$(date +%H:%M) s6l_view: $(grep -ah '合計' $S/fxh/s6l_view_?.out | tr '\n' ' ')"; echo SLOG_DONE
