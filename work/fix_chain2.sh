#!/bin/zsh
# 09/30 fix_chain の後始末(点検で見つけた取りこぼし。ユーザーの指示):
#   A2) ちょうど 110 字の id の取りこぼし 1 変種(…_noise_4。旧名 tid[:110] が …_noise_41 のファイルと同じ名前で「既にある」扱い)
#   B3) LIBERO-90 の旧計画(seed 1 / seed 2)で名前の衝突により作られなかったノイズ 66 変種(fix_chain の B1 の計画と重ならない分)
#   対象以外の id を全部 --exclude に入れて --variants 0 で流す = 計画は対象だけ。
#   ★ 1・2 回目(15:44 / 15:45)は fix_chain の環境変数(PYTHONPATH など)を写し忘れて両方 ModuleNotFoundError で即死し、それでも
#     FIX2_DONE と書いていた(プールには何も書いていない)。環境は fix_chain と同じにし、両方のログが REPLAY_FAST_DONE で終わったときだけ
#     FIX2_DONE と書く。
#   nohup zsh work/fix_chain2.sh >> work/logs/fix_chain2.log 2>&1 &
set -uo pipefail
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*"; }
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1
export MAGICK_HOME=${MAGICK_HOME:-/opt/homebrew}
done_ok() { tail -1 "$1" 2>/dev/null | grep -q "=== REPLAY_FAST_DONE"; }
say "開始"
(
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_lp40 --tc work/evalcfg/tc.json \
    --cats "Light Conditions|Background Textures|Camera Viewpoints|Sensor Noise" --variants 0 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open \
    --exclude /tmp/fix2_lp_excl.txt --skip-base work/evalcfg/unsolvable_base.txt --out work/pool_hrep_lp --workdir /tmp/replay_wd_fix2A --seed 3 > work/logs/fix2_hrep_lp.log 2>&1
  say "A2 終了 $(tail -1 work/logs/fix2_hrep_lp.log)"
) &
(
  ./venv/bin/python work/replay_fast.py --pool work/pool_human_l90 --tc work/evalcfg/tc_l90.json \
    --cats "Sensor Noise" --variants 0 --per-task 5 --demo-rotate --min-bright 10 --speeds 1.0 --mode open --max-steps 300 \
    --exclude /tmp/fix2_l90_excl.txt --skip-base work/evalcfg/l90_unsolvable_base.txt \
    --out work/pool_l90_replay --workdir /tmp/replay_wd_fix2B --seed 41 > work/logs/fix2_l90_lost.log 2>&1
  say "B3 終了 $(tail -1 work/logs/fix2_l90_lost.log)"
) &
wait
if done_ok work/logs/fix2_hrep_lp.log && done_ok work/logs/fix2_l90_lost.log; then
  say "FIX2_DONE"
else
  say "★ FIX2_FAILED(ログの末尾を見ること)"
fi
