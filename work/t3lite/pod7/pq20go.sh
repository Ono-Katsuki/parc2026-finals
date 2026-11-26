#!/bin/bash
# ★ 11/20 19:10 pq19go.sh の後ろに並べる(pq19_done を待つ。走っている台本は触らない)。
# きっかけ: ユーザーの指示→ フライパンの定数の置き換えはやめ、その時間を点に回す。
#   積み上げの計画(records 11/20 15:50)で最後に残っていた「勝った分を全部重ねた版の上に、学んだ『終わり』」を測る。
#   kzd = kzp + 終わりの枝の門(dg_patch.py・head_d5D.pt)+ 聞き直しあり(podrun3d.sh)。行動を出す頭の重みは kzp と同じ(done の枝と門だけ違う)→ 1 つ運ぶ課題の差は発火だけで決まる。
#   1) 配布 4 課題 × init 10 の全重ね off951(相手 kzp_off951。2 つのマグが戻るか + 単品 30 本の対)
#   2) 学習済み cs60 全重ね c951(相手 kzp_c951 46。単品を失わないか)
#   3) 学習外 u951(相手 kzp_u951 24)
#   4) 配布 4 課題 × init 10 摂動なし offcl
#   5) 上限 .15 の続き(kzs15 の c951 が 46 以上のときだけ): kzs15 の u951・c952(相手 kzp_u951・kzp_c952)
#   印 PQ20_DONE(/root/sim/pq20_done)・進み /root/sim/pq20go.log
cd /root/sim || exit 1
until [ -e pq19_done ]; do sleep 30; done
grep -q PQ19_DONE pq19_done || { echo "★ pq19 が正常に終わっていない" > pq20_done; exit 1; }
B=work/t3sub_s6q_ft23b
for d in ${B}_kzd ${B}_kzs15; do [ -d pre/$d ] || { echo "★ 写しが無い $d" > pq20_done; exit 1; }; done
log() { echo "$(date +%H:%M) $1 終わり: $(for t in $2; do echo -n "$t: $(grep -ah '合計' out/${t}_?.out | tr '\n' ' ')| "; done)" >> pq20go.log; }
bash pq2d.sh kzd ${B}_kzd 10200 off951 > pq_kzd_off951.out 2>&1
log 1 "kzd_off951"
grep -q "起動せず" pq_kzd_off951.out && { echo "★ kzd のサーバが起動しない" > pq20_done; exit 1; }
bash pq2d.sh kzd ${B}_kzd 10200 c951 > pq_kzd_c951.out 2>&1
log 2 "kzd_c951"
bash pq2d.sh kzd ${B}_kzd 10200 u951 > pq_kzd_u951.out 2>&1
log 3 "kzd_u951"
bash pq2d.sh kzd ${B}_kzd 10200 offcl > pq_kzd_offcl.out 2>&1
log 4 "kzd_offcl"
s=$(grep -ah '合計' out/kzs15_c951_?.out | awk '{s += $3} END {print s + 0}')
if [ "$s" -ge 46 ]; then
  bash pq2s.sh kzs15 ${B}_kzs15 10240 u951 c952 > pq_kzs15_u951c952.out 2>&1
  log 5 "kzs15_u951 kzs15_c952"
else echo "$(date +%H:%M) 5 は飛ばした(kzs15_c951 = $s)" >> pq20go.log; fi
echo PQ20_DONE > pq20_done
