#!/bin/zsh
# 10/28 R3 T3 格子の関節のマス(引き出しの開閉・電子レンジの扉・コンロ、40 課題)の手本。★ Mac の sim は 20:00 から・格子の 1 巡目(r3_gen_grid.sh)が終わってから。
#   課題 = work/gen_t3_art.py → work/t3_grid_art(BENCH.json・MANIFEST.tsv)
#   先生 = work/teacher/teacher_art.py(人手の関節の区間を部位の座標で写して追う。init = 逆向きの種の終わりの状態+ロボットはホーム、無ければ bddl のサンプル)
#   init は work/t3_grid_art_init/<課題>.pruned_init に残る(2 回目からは読むだけ)。見た目の変種は r3_gen_grid.sh と同じ --vis --vis-force
#   起動: nohup zsh work/r3_gen_art.sh > work/logs/r3_gen_art.out 2>&1 &
cd ~/dev/PARC2026_pre
export MUJOCO_GL=glfw PYTHONPATH="$HOME/dev/LIBERO-plus:$HOME/dev/PARC2026_pre" PARC_LIBERO="$HOME/dev/LIBERO-plus" MPLBACKEND=Agg PYTHONUNBUFFERED=1 TV1_FF=1 TV1_TNOISE=0.05 TX_BLACK_REDRAW=6 MAGICK_HOME=/opt/homebrew
NSH=${NSH:-3}; NI=${NI:-3}; SEED=${SEED:-0}
OUT=${OUT:-work/pool_t3art1028}
mkdir -p work/logs
[ -f work/t3_grid_art/BENCH.json ] || ./venv/bin/python -I work/gen_t3_art.py --check || exit 1
echo "$(date '+%m/%d %H:%M') 関節 開始(シャード $NSH、init $NI 本/課題)→ $OUT"
# init は課題ごとに 1 回だけ作る(シャードは課題名で割るので同じ課題を 2 つのシャードが作ることはない)
for i in $(seq 0 $((NSH - 1))); do
  nice -n 5 ./venv/bin/python work/teacher/teacher_art.py --tasks work/t3_grid_art --inits $NI --vis --vis-force --seed $((7100 + SEED * 10 + i)) \
    --shard $i/$NSH --out $OUT > work/logs/t3art1028_$i.log 2>&1 &
done
wait
python3 -I - $OUT <<'PY'
import json, glob, sys
from collections import Counter
rs = [r for f in glob.glob(sys.argv[1] + "/summary_*.json") for r in json.load(open(f))]
ok = [r for r in rs if r["ok"]]
print(f"  試行 {len(rs)}・成功 {len(ok)}・成功した課題 {len({r['task'] for r in ok})} / {len({r['task'] for r in rs})}")
print("  失敗の内訳", dict(Counter(r["why"][:14] for r in rs if not r["ok"]).most_common(8)))
print("  動作別の成功", dict(Counter(r["kind"] for r in ok)), " 分類別", dict(Counter(r["class"] for r in ok)))
PY
echo "$(date '+%m/%d %H:%M') ART_DONE 手本 $(ls $OUT/*.npz 2>/dev/null | wc -l | tr -d ' ') 本 → $OUT"
