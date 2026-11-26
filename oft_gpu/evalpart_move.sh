#!/bin/bash
# ★ 10/31 ~/data の空き確保: 評価の作業用の写し(~/data/parc/evalpart/<名前>)のうち、評価が済んで results/<名前>/DONE があり、
#   npz の名前と大きさが results/ と全部一致するものを /work/evalpart_done へ移す(消さない)。記録 records/2026-10-30/r3x.md。
#   r3_pi.sh / launch_r3t1ms.sh は評価の最後に evalpart → results へ cp -r するので、済んだ評価は ~/data に 2 部ずつあった(計 22GB)。
#   済んだ評価の evalpart は誰も読まない(どのレーンも results/DONE を先に見て飛ばす)。未完の評価(続きから使う)は残す。
#   先に push(錠の中)して S3 に両方あることを保ってから移す。台帳 ~/data/parc/deletion_ledger.txt に 1 行。
#   usage: setsid nohup bash ~/r3x/evalpart_move.sh >> ~/r3x/evalpart_move.log 2>&1 < /dev/null &
set -uo pipefail
P=$HOME/data/parc; L=$P/deletion_ledger.txt; DST=/work/evalpart_done
say() { echo "$(date '+%m/%d %H:%M') evalpart_move: $*"; }
df -h ~/data | tail -1
say "push(錠の中)"
( flock -w 900 9; parc-home-sync data-push ) 9>/work/.push.lock 2>&1 | tail -2
mkdir -p "$DST"; n=0; kept=0
for d in "$P"/evalpart/*/; do
  d=${d%/}; b=${d##*/}
  [ -f "$P/results/$b/DONE" ] || { kept=$((kept + 1)); continue; }
  A=$(cd "$d" && find . -type f -name '*.npz' -printf '%P %s\n' | sort | md5sum | cut -c1-12)
  R=$(cd "$P/results/$b" && find . -type f -name '*.npz' -printf '%P %s\n' | sort | md5sum | cut -c1-12)
  [ "$A" = "$R" ] || { say "★ $b の npz が results と違う → 残す"; kept=$((kept + 1)); continue; }
  mv "$d" "$DST/$b" && n=$((n + 1))
done
echo "$(date -u '+%Y-%m-%d %H:%M UTC') 移動(消してはいない): ~/data/parc/evalpart の評価済み $n 個(results/ と npz の名前・大きさが一致する複製、計約 21GB)→ /work/evalpart_done(セッションの終わりに消える)。S3 には evalpart・results とも残る。理由: ~/data の空き 6.5GB に T3 の再開点(約 3.4GB)と評価の書き込みが入らない。oft_gpu/evalpart_move.sh" >> "$L"
say "移した $n 個・残した $kept 個"; df -h ~/data | tail -1
say "EVALPART_MOVE_DONE"
