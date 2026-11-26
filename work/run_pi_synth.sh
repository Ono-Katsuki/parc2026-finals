#!/bin/zsh
# 採取の完了を待って π を広い逆転タスクで学習する(2026-09-09)。
#   ★ Mac RAM 24GB: π 学習(21GB)と sim は同居できない。採取の完走を待つ。
cd ~/dev/PARC2026_pre
[ -e work/logs/NO_PI ] && { echo "$(date '+%m/%d %H:%M') ★ NO_PI フラグあり。π 学習を起動しない(データ拡張を優先)"; exit 0; }
say() { echo "$(date '+%m/%d %H:%M') $*" }
say "採取の終了を待つ"
while pgrep -f "harvest_search[.]py" > /dev/null || pgrep -f "rh_official[.]py" > /dev/null \
   || pgrep -f "make_pool_init[.]py" > /dev/null || pgrep -f "run_harvest_full[.]sh" > /dev/null; do sleep 120; done
say "採取 完了"
# ★ 採取中に生成器を直した(指示文の節飲み込み / 前置詞 / E の自己参照)。
#   言語だけの差は貼り替え、goal が変わったタスクのデモは落とす。
say "0) 生成器の修正を反映(bddl を作り直して npz の指示を貼り替え)"
venv/bin/python work/gen_t3_bench.py --out work/t3_pool --per 999 2>&1 | grep "計 "
venv/bin/python - <<'PY2'
from pathlib import Path
import shutil
held={p.stem for p in Path("work/t3_bench2").glob("*.bddl")}
tr=Path("work/t3_pool/train"); tr.mkdir(exist_ok=True)
for f in tr.glob("*.bddl"): f.unlink()
n=0
for p in sorted(Path("work/t3_pool").glob("*.bddl")):
    if p.stem in held: continue
    shutil.copy(p, tr/p.name); n+=1
print(f"  学習候補 {n}")
PY2
venv/bin/python work/refresh_pool_instr.py --pool work/pool_t3_synth --bddl work/t3_pool/train | tail -5; venv/bin/python work/refresh_pool_instr.py --pool work/pool_t3_broad --bddl work/t3_pool/train | tail -5
n=$(ls work/pool_t3_synth/*.npz 2>/dev/null | wc -l | tr -d ' ')
say "  採取できたタスク $n"
[ "$n" -ge 8 ] || { say "★ $n タスクしか無い。学習に進まない"; exit 1; }
say "デモ本数:"
venv/bin/python - <<'PY'
import glob, json, numpy as np
tot=0
for f in sorted(glob.glob("work/pool_t3_synth/*.npz")):
    m=json.loads(str(np.load(f, allow_pickle=True)["meta"]))
    k=sum(1 for e in m["episodes"] if e.get("success")); tot+=k
print(f"  合計 {tot} 本 / {len(glob.glob('work/pool_t3_synth/*.npz'))} タスク")
PY
# ★ 順方向デモを混ぜ戻す(2026-09-09、文献調査を受けて)
#   ・破滅的忘却: 元データ 20〜50% の replay が最も確実(EWC はロボット方策では無効)
#   ・言語条件付け: 同じ場面で指示により行動が変わるデータが要る
#     (IGAR 実測: OpenVLA-OFT は矛盾指示でも 90.2〜99.8% で元タスクを実行し続ける
#      = 言語をほぼ見ていない。InstructMove: 指示を消しても π0.5 の reach は 0.99)
#   ・RECALL: replay は量よりカバレッジ。タスクは全部残し 1 タスクあたりを削る
say "0b) 順方向デモを混ぜる"
rm -rf work/pool_synth_mix; mkdir -p work/pool_synth_mix/rev work/pool_synth_mix/fwd
# ★ 2026-09-10 夕: 逆転データは合成 init(公式分布)のプールを主に、旧プール(順方向終了状態の init)も
#   多様性のため併用する(task_id は meta から取るので同名ファイルでも別ディレクトリなら共存できる)
mkdir -p work/pool_synth_mix/rev/synth work/pool_synth_mix/rev/old
for f in work/pool_t3_synth/*.npz; do ln -f "$f" "work/pool_synth_mix/rev/synth/$(basename $f)"; done
for f in work/pool_t3_broad/*.npz; do ln -f "$f" "work/pool_synth_mix/rev/old/$(basename $f)"; done
mkdir -p work/pool_synth_mix/rev/alt
for f in work/pool_t3_synth_alt/*.npz; do ln -f "$f" "work/pool_synth_mix/rev/alt/$(basename $f)"; done
venv/bin/python work/subsample_pool.py --src work/pool_human_replay \
  --out work/pool_synth_mix/fwd --per-task 10
venv/bin/python - <<'PY2B'
import numpy as np, glob, json
def n(p):
    t = 0
    for f in glob.glob(p):
        t += len(json.loads(str(np.load(f, allow_pickle=True)["meta"]))["episodes"])
    return t
r = n("work/pool_synth_mix/rev/*/*.npz"); f = n("work/pool_synth_mix/fwd/*.npz")
print(f"  逆転 {r} 本 / 順方向 {f} 本 = 順方向 {100*f/max(r+f,1):.0f}%")
PY2B

say "π 学習を着火(v044 起点、8,000 step、k=8、順方向混ぜ戻しあり)"
MINFILES=8 GATE_MAX=0.5 TAG=synth DATA=work/pool_synth_mix STEPS=8000 \
  TRAINER=work/train_sft_pi05_fast.py EXTRA="--k-noise 8 --device mps" \
  zsh work/chain_pi_t3_broad.sh > work/chain_synth.log 2>&1
say "PI_SYNTH_DONE rc=$?"
grep -E "★ 成功|bench2|旧 holdout|checkpoint sha" work/chain_synth.log | tail -8
