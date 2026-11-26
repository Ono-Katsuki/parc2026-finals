#!/bin/bash
# ★ 11/20 17:15 pq15go.sh の差し替え(親だけ pid で止めた後に起動。pq12go.sh は触らない)。摂動なしで落ちた原因がログで分かったので、切り分けでなく直しの候補を先に測る。
# 分かったこと(/root/sim/zwhy.py・軌跡): サラダドレッシング ep0 ×2 = 最初の点が 6cm 高く、±5mm の高さの止めが補正器の下向きの直しを塞いだ。
#   フライパン(KS9 ep0)・本(STUDY2 ep1)= 切り出し版の向きの網が基準と逆へ回した。本(STUDY1 ep0)は高さも向きも基準と同じ = 揺れ。
# 直しの候補(どれも kzp の写し): kza = 高さの止めを片側だけに(上 +5mm・下は 7cm まで通す。za_patch.py)/ kzn = 向きの網 yc_book・yc_fp を外す / kzan = 両方
#   (1) kza・kzan の摂動なし (2) kzn の摂動なし + 基準 pbs の摂動なしをもう 1 回(揺れの幅) (3) kza・kzan の全重ね c951(kzp 46 を保つか)
#   (4) pbs と kzp の全重ね 種 952(積み上げが別の種で再現するか。pq2s.sh)   印 PQ16_DONE
cd /root/sim || exit 1
until [ -e pq12_done ]; do sleep 30; done
grep -q PQ12_DONE pq12_done || { echo "★ pq12 が正常に終わっていない" > pq16_done; exit 1; }
two() {   # two <台本> <名1> <写し1> <名2> <写し2> <ポート> <条件>(出力は pq_<名>_<条件>.out)
  for d in $3 $5; do [ -d pre/$d ] || { echo "★ 写しが無い $d" > pq16_done; exit 1; }; done
  bash $1 $2 $3 $6 $7 > pq_$2_$7.out 2>&1 &
  sleep 40
  bash $1 $4 $5 $(($6 + 20)) $7 > pq_$4_$7.out 2>&1 &
  wait
  echo "$(date +%H:%M) $2 $4 $7 終わり: $(grep -ah '合計' out/$2_$7_?.out out/$4_$7_?.out | tr '\n' ' ')" >> pq16go.log
}
B=work/t3sub_s6q_ft23b
two pq2t.sh kza ${B}_kza kzan ${B}_kzan 9640 ccl
two pq2t.sh kzn ${B}_kzn pbs2 $B 9680 ccl
two pq2t.sh kza ${B}_kza kzan ${B}_kzan 9720 c951
two pq2s.sh pbs $B kzp ${B}_kzp 9760 c952
echo PQ16_DONE > pq16_done
