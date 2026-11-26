#!/bin/zsh
# 10/28 夜の Mac 格子チェーン(T3 網羅、records/2026-10-28/t3_grid_coverage.md)。★ Mac の sim はユーザーの許可で 20:00 から。
#   1 巡目(PASS=1、20:06 起動)と、置き直しで直した 14 課題の先生(work/pool_t3g1028_p1c)が終わるのを待ってから:
#     PASS=3 の掃引 a(引き出しから出す 190・STUDY4 32 を 1 回ずつ = 歩留まりを先に見る、約 1.3h)
#     → PASS=2(1 巡目で成功した課題を init 7 本足して 10 本へ、約 4.6h)
#     → PASS=3 の掃引 b(残りの init、約 2.7h)
#   ★ 10/28 22:50 組み直し: 掃引 a と関節・本が終わって Mac が空いたので、PASS=3 の掃引 a を NSH=2 で前倒し(r3_gen_grid_p3a.out)。
#     このチェーンは 1 巡目(PASS=1)と PASS=3 掃引 a の両方の終わりを待って PASS=2 → PASS=3 掃引 b だけを回す。
#   ★ 待ち合わせは pgrep を使わない(負荷時にすり抜けた前例)→ 出力の終わりの印で判定。重ね起動はロックで防ぐ。
#   起動: nohup zsh work/r3_gen_grid_chain.sh > work/logs/r3_gen_grid_chain.out 2>&1 &
cd ~/dev/PARC2026_pre
LOCK=work/t3g1028/chain.lock
mkdir $LOCK 2>/dev/null || { echo "既に動いている($LOCK)→ 重ねない"; exit 1; }
trap 'rmdir $LOCK' EXIT
L=work/logs
echo "$(date '+%m/%d %H:%M') 待機: 1 巡目と PASS=3 掃引 a(前倒し)の終わり"
until grep -q GRID_P1_DONE $L/r3_gen_grid_p1.out 2>/dev/null && grep -q GRID_P3_DONE $L/r3_gen_grid_p3a.out 2>/dev/null; do sleep 60; done
echo "$(date '+%m/%d %H:%M') 1 巡目: $(tail -1 $L/r3_gen_grid_p1.out)"
echo "$(date '+%m/%d %H:%M') PASS=3 掃引 a: $(tail -1 $L/r3_gen_grid_p3a.out)"
PASS=2 zsh work/r3_gen_grid.sh > $L/r3_gen_grid_p2.out 2>&1
echo "$(date '+%m/%d %H:%M') PASS=2: $(tail -1 $L/r3_gen_grid_p2.out)"
PASS=3 SWEEPS=b zsh work/r3_gen_grid.sh > $L/r3_gen_grid_p3b.out 2>&1
echo "$(date '+%m/%d %H:%M') PASS=3 掃引 b: $(tail -1 $L/r3_gen_grid_p3b.out)"
echo "$(date '+%m/%d %H:%M') CHAIN_DONE"
