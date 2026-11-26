#!/bin/zsh
# chain3 と j03b 採取の完了を待って、公式init起点データ(初回82 + j03 + j03b)だけで chain4。
# ★ 初回/j03 の red mug は指幅0.008の「掬い上げ」把持(欠陥)なので除外し、j03b(胴掴み)だけ使う。
cd ~/dev/PARC2026_pre
while pgrep -f "queue_chain3.sh|chain_pi_t3_human.sh" > /dev/null || kill -0 14817 2>/dev/null; do sleep 120; done
echo "=== chain3/j03b 終了を確認 $(date '+%m/%d %H:%M') → chain4(公式init起点) 開始 ==="
rm -rf work/pool_official; mkdir -p work/pool_official/rev
for d in pool_t3_official pool_t3_official_j03; do
  for f in work/$d/*.npz; do case "$f" in *red_mug*) continue;; esac; ln "$f" "work/pool_official/rev/${d}__$(basename $f)"; done
done
for f in work/pool_t3_official_j03b/*.npz; do ln "$f" "work/pool_official/rev/j03b__$(basename $f)"; done
echo "束ね: rev $(ls work/pool_official/rev | wc -l)"
MINFILES=3 GATE_MAX=0.5 TAG=official DATA=work/pool_official STEPS=2000 zsh work/chain_pi_t3_official.sh
