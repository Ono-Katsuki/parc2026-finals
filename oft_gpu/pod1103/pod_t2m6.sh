#!/bin/bash
# ★ 11/04 T2 r3t2m6(ユーザーの指示)。r3t2m5(303 vs 41k 313)の反省: 通しの手本(失敗までの迷い + 先生)を元の手本と差し替えた(中央 229 vs 137 step)→ 時間切れ 37 vs 25。
#   今回: 元の 5,713 本は全部残す。平滑化に成功した 268 本(ppds50〜52)の引き継ぎ点 t0 の 5 step 前からの尾だけを足す(通しのまま 93 本は外す)・倍率 ×2(本数で約 8.6%)。
#   41k から・学習率は r3t2m4 と同じ山 1.03e-5。21:20 JST に終わる step 数(0.7 秒/step の見込み、上限 12,000)。expert を HF pi/r3/r3t2m6/ へ。判定は Mac の memG(41k は Mac 312)。
set -uo pipefail
P=$HOME/data/parc; K=/work/kit; PY=$HOME/venv_pi/bin/python; TC=$K/work/evalcfg/tc.json; TAG=r3t2m6; SEL=$P/r3gen/dgte_t2sm4; MIX=/work/mix_r3_$TAG; RUN=/work/pi/runs/pi_$TAG
T2CATS='Robot Initial States,Sensor Noise,Camera Viewpoints,Objects Layout'; say() { echo "$(date -u '+%m/%d %H:%M:%S') t2m6: $*"; }
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1
if [ ! -f $SEL/.done ]; then
  rm -rf $SEL; mkdir -p $SEL
  $PY - $P/r3gen $SEL <<'PYS' || { say "★ 尾の作成"; exit 1; }
import ast, glob, json, os, sys
import numpy as np
G, out = sys.argv[1:3]
for f in glob.glob(G + "/dgte_t2sm2/*.npz"):
    os.symlink(f, os.path.join(out, os.path.basename(f)))
def t0_of(name):
    m = json.loads(str(np.load(f"{G}/dagt2_fill_41k/{name}", allow_pickle=True)["meta"])); mk = m["maker"]
    mk = mk if isinstance(mk, dict) else ast.literal_eval(mk)
    return int(mk["t0"])
def cut(arr, s):
    if arr.dtype == object:
        return arr[s:]
    b = bytes(np.asarray(arr, np.uint8)); i = 0; k = 0
    while i < len(b) and k < s:
        i += 4 + int.from_bytes(b[i:i + 4], "little"); k += 1
    return np.frombuffer(b[i:], np.uint8).copy()
seen = set(); n = bad = 0; ls = []; t0s = []
for src in ("ppds50_i0", "ppds51_i0", "ppds52_i0"):   # 平滑化の強い順、1 課題 1 本
    for f in sorted(glob.glob(f"{G}/{src}/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); t = m["task_id"]
        if t in seen:
            continue
        try:
            t0 = t0_of(m["replay_src"][0])
        except Exception as e:
            bad += 1; continue
        s = max(0, t0 - 5); T = len(z["state_0"])
        if T - s < 8:
            bad += 1; continue
        d = {"action_0": z["action_0"][s:], "state_0": z["state_0"][s:], "front_0": cut(z["front_0"], s), "wrist_0": cut(z["wrist_0"], s)}
        if "joint_0" in z.files:
            d["joint_0"] = z["joint_0"][s:]
        m["episodes"][0]["steps"] = T - s; m["tail_of"] = os.path.basename(f); m["tail_start"] = s
        np.savez_compressed(os.path.join(out, "tail41k__" + os.path.basename(f).replace("__", "_")), meta=json.dumps(m, ensure_ascii=False), **d)
        seen.add(t); n += 1; ls.append(T - s); t0s.append(t0)
print(f"  尾 {n} 本・作れない {bad}・長さ 中央 {int(np.median(ls))}・t0 中央 {int(np.median(t0s))}")
PYS
  touch $SEL/.done
fi
NT=$(ls $SEL | grep -c '^tail41k__'); say "選び出し $(ls $SEL | grep -c npz$) 本(尾 $NT)"; [ "$NT" -ge 100 ] || { say "★ 尾が少ない"; exit 1; }
if [ ! -f $MIX/BOOST.json ]; then
  rm -rf $MIX; : > /work/holdout_none.txt
  $PY $K/oft_gpu/make_mix.py --leg bal --cap 3000 --max-dup 1 --task-cap 0 --cats "$T2CATS" --jerk-drop 0 --l90-share 0 --ruler-init-min 0 --sources $SEL --jerk-cache /work/pi/jerk_cache_t2m6.json --tc $TC --out $MIX --meta-out /work/pi/mix_meta_$TAG.json > $P/r3_mix_$TAG.log 2>&1 || { say "★ make_mix"; tail -4 $P/r3_mix_$TAG.log; exit 1; }
  $PY $K/oft_gpu/boost_select.py $MIX 2 --src-re '^tail41k$' 2>&1 | tail -3 || { say "★ boost"; exit 1; }
fi
[ -f $MIX/BOOST.json ] || { say "★ BOOST が無い"; exit 1; }
END=$(date -d '2026-11-04 12:20 UTC' +%s)
say "GPU の空き 30GB を待つ"
until [ "$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | tr -dc 0-9)" -ge 30000 ]; do sleep 30; [ "$(date +%s)" -lt $((END - 2400)) ] || { say "★ 時間切れ"; exit 1; }; done
STEPS=$(( (END - $(date +%s)) * 10 / 7 )); [ $STEPS -gt 12000 ] && STEPS=12000
say "学習 $STEPS step(lr 1.03e-5・ckpt 半分)"
( cd $K && HF_HUB_CACHE=$K/finals_pi/model_weights/hf_cache/hub HF_HUB_OFFLINE=1 PARC_REC_JOINT=1 $PY work/train_sft_pi05_fast.py --policy /work/t2_41k/policy --data $MIX --labels $K/work/pool_labels.csv --holdout 0 --holdout-file /work/holdout_none.txt --device cuda --suffix-dtype fp32 --lr 1.03e-5 --surface expert --k-noise 1 --batch 8 --steps $STEPS --ckpt-steps $((STEPS / 2)) --resume-dir $P/resume_r3/$TAG --save-full --out $RUN ) >> $P/r3_train_$TAG.log 2>&1 || { say "★ 学習が落ちた"; tail -4 $P/r3_train_$TAG.log; df -h /workspace | tail -1; exit 1; }
for spec in "$RUN/ckpt_$((STEPS / 2)):$((STEPS / 2))" "$RUN/checkpoint:$STEPS"; do
  d=${spec%%:*}; n=${spec##*:}; rm -rf /work/exp_$TAG/expert_$n
  $PY $K/oft_gpu/export_expert.py $d /work/exp_$TAG/expert_$n | cut -c1-140
  HF_TOKEN=$(cat $P/.hf_token_models) $PY -c "
from huggingface_hub import HfApi
HfApi().upload_folder(folder_path='/work/exp_$TAG/expert_$n', path_in_repo='pi/r3/$TAG/expert_$n', repo_id='HF_MODELS_USER/parc2026-models', repo_type='dataset', commit_message='pod1104 $TAG expert_$n'); print('HFX_OK $n')" 2>&1 | tail -1 | cut -c1-160
done
say "T2M6_DONE $STEPS"
