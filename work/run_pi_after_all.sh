#!/bin/zsh
# f5rep 測定 → 採取再開 → 採取完了 → π 学習 → 診断(2026-09-09)。
#   ★ 採取を前面で回す構成だと、外から採取を止めたときに学習へ進んでしまう。
#     ここでは「f5rep チェーンも採取も両方いなくなる」まで待つ。
cd ~/dev/PARC2026_pre
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "f5rep 測定と採取の完了を待つ"
sleep 120
while pgrep -f "run_f5rep_bench[.]sh" > /dev/null || pgrep -f "harvest_search[.]py" > /dev/null \
   || pgrep -f "rh_official[.]py" > /dev/null || pgrep -f "make_pool_init[.]py" > /dev/null \
   || pgrep -f "probe_lang_v2[.]py" > /dev/null; do sleep 120; done
say "すべて完了。採取できたタスク $(ls work/pool_t3_broad/*.npz 2>/dev/null | wc -l | tr -d ' ')"
say "=== π 学習 ==="
zsh work/run_pi_broad.sh > work/logs/pi_broad_chain.log 2>&1
say "PI_DONE rc=$?"
grep -E "★ 成功|bench2|旧 holdout|逆転 .* 順方向" work/logs/pi_broad_chain.log | tail -8
say "=== 診断(OFT 45k を旧 holdout の成立 31 タスクで) ==="
zsh work/run_diag_only.sh > work/logs/diag.log 2>&1
say "ALL_DONE"
