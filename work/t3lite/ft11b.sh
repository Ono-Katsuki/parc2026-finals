#!/bin/zsh
# ★ 11/10 Qwen の置き場所の網羅(gt_cover: 全 133 課題・評価と別の init・E 型の置き場所つき)を 2 倍で足して 0.8B を 1 エポック(ft11)。
#   根拠: 推定の規則は置き場所 Qwen ±5mm で 12/80、本当の置き場所で 19/80(E 型 1→5・A 型 6→9)。E 型の置き場所は今まで正解が null だった
set -e
# ★ 11/10 15:50 作り直し: spd チェーン(T1/T2 の速さ確認)の後に単独で走らせる。ft10 の評価は済み(ground10_u40e.json 80 件)
cd ~/dev/PARC2026_pre; PY=./venv/bin/python; T=work/t3lite; D=$T/refd; M=$T/mini22
n=0; until grep -q SPD_ALL_DONE work/t2eval/pte/spd.out 2>/dev/null || [ $n -ge 3 ]; do sleep 60; if ps ax | grep -q "[p]te/spd.sh"; then n=0; else n=$((n+1)); fi; done; echo "$(date +%H:%M) ft11 開始"
for i in $(seq 1 180); do [ $(df -k ~ | tail -1 | awk "{print int(\$4/1048576)}") -ge 6 ] && break; sleep 60; done; [ $(df -k ~ | tail -1 | awk "{print int(\$4/1048576)}") -ge 6 ] || { echo "ディスク空きが 6GB 未満のまま 3 時間 → 停止"; exit 1; }
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 PYTORCH_ENABLE_MPS_FALLBACK=1
G=$T/ground5_Qwen3.5-0.8B_rot180_ft_gt_u40e.json
ev() { caffeinate -i $PY $T/vlm_ground5.py Qwen/Qwen3.5-0.8B rot180 --adapter $T/$1 --force-place --gt $T/gt_u40e 2>&1 | grep -E 'pick|place|秒/枚|Error' || true; mv $G $T/$2; [ "$($PY -c "import json;print(len(json.load(open('$T/$2'))))")" = 80 ] || { echo "件数が 80 でない $2"; exit 1; }; }
caffeinate -i $PY $T/vlm_ft5.py Qwen/Qwen3.5-0.8B $T/ft11_q08 --epochs 1 --data $T/gt_pool,$T/gt_train,$T/gt_t3d,$T/gt_t3d,$T/gt_t3d,$T/gt_cover,$T/gt_cover > $T/ft11.log 2>&1
grep -q FT_DONE $T/ft11.log || { echo "学習が完走せず停止"; exit 1; }
ev ft11_q08 ground11_u40e.json
./venv/bin/python - <<'P'
import json, numpy as np
T = "work/t3lite/"; g8 = {(r["task"], r["ep"]): r for r in json.load(open(T + "ground810_u40.json"))}
for f in ("ground10_u40e", "ground11_u40e"):
    d = json.load(open(T + f + ".json")); pk = [r["pick_xy"] for r in d if r["pick_xy"] is not None]
    for ty in ("ACD", "E"):
        pl = [r["place_xy"] for r in d if r.get("place_xy") is not None and r["task"][0] in ty]
        print(f, "置く", ty, "n", len(pl), "中央", round(float(np.median(pl)), 2) if pl else None, "2.5cm内", sum(x <= 2.5 for x in pl), "5cm内", sum(x <= 5 for x in pl))
    print(f, "掴む 中央", round(float(np.median(pk)), 2), "2.5cm内", sum(x <= 2.5 for x in pk), "5cm内", sum(x <= 5 for x in pk))
pk8 = [r["pick_xy"] for r in g8.values() if r["pick_xy"] is not None]; print("ground810 掴む 中央", round(float(np.median(pk8)), 2), "5cm内", sum(x <= 5 for x in pk8))
out = []   # 掴むは ft7(ground810 の掴む)・置くは ft11
for r in json.load(open(T + "ground11_u40e.json")):
    o = dict(g8[(r["task"], r["ep"])]); a = json.loads(o["ans"]); a["place"] = json.loads(r["ans"]).get("place"); o["ans"] = json.dumps(a); o["place"], o["place_xy"], o["has_place"] = r["place"], r["place_xy"], r["has_place"]; out.append(o)
json.dump(out, open(T + "ground811_u40.json", "w"), ensure_ascii=False, indent=1); print("ground811", len(out))
P
export PYTHONPATH=$HOME/dev/LIBERO-plus PARC_LIBERO=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw MAGICK_HOME=/opt/homebrew OMP_NUM_THREADS=2
export SENSE_CLIP=.1 SENSE_GATE=.012 RIM=1 RIM_SIDE=eef BOW=32 TFIX=1 DREF_CLIP=.04 PLACE_HYS=1 PLACE_NEAR=.04 HELD_W=1 NEAR=$D/near5.pt WIDE=1 MISSW=.002 RIM_KEYS=bowl,plate,mug PLACE_CLIP=.005
for g in ground811 ground11; do
  J=$T/${g}_u40.json; [ $g = ground11 ] && J=$T/ground11_u40e.json
  for k in 0 1 2; do caffeinate -i $PY $T/mini3.py eval --sense-teacher --ref $D/dref5.pt --qwen-json $J --shard $k/3 --out $M/rule_${g}_$k.json > $M/rule_${g}_$k.log 2>&1 & done; wait
  [ "$(cat $M/rule_${g}_?.log | grep -c EVAL_DONE)" = 3 ] || { echo "測定が完走せず停止 $g"; exit 1; }
  cat $M/rule_${g}_?.log | grep EVAL_DONE | awk -v t=$g '{split($3,a,"/");s+=a[1];n+=a[2];l+=$5;c+=$7;x+=$9} END{print "推定の規則 " t " ±5mm: 成功",s"/"n,"持ち上げ",l,"5cm",c,"衝突",x}'
  $PY -c "
import json,glob; R=sum((json.load(open(f)) for f in sorted(glob.glob('$M/rule_${g}_?.json'))),[]); print('  ep0',sum(r['success'] for r in R if r['ep']==0),'/40'); [print('   ',r['task'][:70],'ep',r['ep']) for r in R if r['success']]"
done
echo FT11_DONE
