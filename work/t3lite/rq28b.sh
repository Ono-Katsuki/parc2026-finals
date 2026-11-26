#!/bin/zsh
# ★ 11/23 05:55 rq28.sh の写し = 2 本目の列(ロック .mac_busy2・ポート +20)。Qwen を 170 秒待つ写し(nt 系)だけに使う(負荷で step がずれない)。1 本目と同じ「版:組:シャード」を並べない。再生(rp.sh)とは重ねない。
# ★★ 11/23 06:05 使わない: 2 本同時に走らせたら 10 分で swap 1.9 → 9.5GB・ディスクの空き 0GB(サーバ 1 つが top の MEM で 11〜12GB。ps の RSS 0.6GB には MPS の分が出ない)。列は 1 本だけ。
# ★ 11/22 13:30 rq27.sh の写し + 組 d951・dcl(引き出しの椀の作り直した init)。
# ★ 11/22 02:15 rq26.sh の写し + 版の名前が dbg で終わるときだけサーバに T3_DBG(測定専用の書き出し)を渡す。
# ★ 11/22 02:00 朝までの T3 の対の列(Mac・直列・提出の形のまま = 環境変数なし)。rq25.sh の続きで、順番を「情報が早く出る順」に並べ直し、全部の本で軌跡も取る(滑らかさの 6 指標の対に使う)。
#   usage: nohup work/t3lite/rq26.sh "<版:組[:シャード]> ..." > work/t3lite/fxh/rq26.out 2>&1 &     版 = work/t3sub_<版>s・組 = off951 | offcl | c951 | u951・シャード = 0 | 1 | 省くと両方
#   出力 fxh/rq_<版>_<組>_<k>.out(済みは飛ばす)・軌跡 fxh/rq_<版>_<組>_tj  印 RQ27_DONE
cd ~/dev/PARC2026_pre || exit 1; S=work/t3lite; L=work/t2eval/.mac_busy2; B="--meta work/t3_train/BENCH.json"; F=$HOME/dev/PARC2026_final/compe/t3/assets/init_files/libero_t3
while kill -0 ${WAITPID:-1} 2>/dev/null && [ -n "$WAITPID" ]; do sleep 10; done
[ -n "$WAITPID" ] && [ "$(cat $L 2>/dev/null)" = "$STALE" ] && rm -f /Users/USER/dev/PARC2026_pre/work/t2eval/.mac_busy2
until ( set -o noclobber; echo "rq28b $$" > $L ) 2>/dev/null; do sleep 20; done; trap "rm -f /Users/USER/dev/PARC2026_pre/work/t2eval/.mac_busy2" EXIT
for it in ${=1}; do v=${it%%:*}; r=${it#*:}; s=${r%%:*}; ks="0 1"; [ "$r" != "$s" ] && ks=${r#*:}; D=work/t3sub_${v}s
  [ -d $D/model_weights ] || { echo "★ 置き場が無い $v"; continue; }
  case $s in
    off951) bd=work/t3sub/offb; id=$F; ex="--cond-hard --cond-seed 951"; pt=9181; n=10 ;;
    offcl)  bd=work/t3sub/offb; id=$F; ex=""; pt=9183; n=10 ;;
    c951)   bd=work/t3sub/cs; id=work/t3_gtr_init_h; ex="--cond-hard --cond-seed 951"; pt=9185; n=2 ;;
    u951)   bd=work/t3sub/g17_u40; id=work/t3_u55_init_h; ex="--cond-hard --cond-seed 951"; pt=9187; n=2 ;;
    d951)   bd=work/t3sub/drw; id=work/t3_drw_init_h; ex="--cond-hard --cond-seed 951 --video-dir work/t3lite/fxh/vid_${v}_d951"; pt=9189; n=4 ;;   # ★ 11/22 引き出しの椀(椀が引き出しの中にある作り直した init・mk_drw_init.py)。シャードは 0 だけ
    dcl)    bd=work/t3sub/drw; id=work/t3_drw_init_h; ex="--video-dir work/t3lite/fxh/vid_${v}_dcl"; pt=9191; n=4 ;;
    *) echo "★ 知らない組 $s"; continue ;;
  esac
  for k in ${=ks}; do nm=rq_${v}_${s}_$k; [ -s $S/fxh/$nm.out ] && grep -aq '合計' $S/fxh/$nm.out && continue
    xe=""; [[ $v == *dbg ]] && xe="T3_DBG=$PWD/$S/fxh/$nm.dbg.jsonl"
    PARC_T3_TRAJ=$PWD/$S/fxh/rq_${v}_${s}_tj XENV="$xe" VIS_ONLY="" EXTRA="$B $ex" $S/e2eqx.sh $nm $D ${bd}_$k $id $n $((pt+k+20)) > $S/fxh/$nm.out 2>&1 < /dev/null; sleep 15
    echo "$(date +%H:%M) $nm: $(grep -ah '合計' $S/fxh/$nm.out | tr '\n' ' ')"; done
done
echo "$(date +%H:%M) RQ27_DONE"
