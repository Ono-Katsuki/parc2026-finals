#!/bin/zsh
# 09/11 深夜: (a) 箱型の init を小さい yaw で作り直し (b) 配布 4 本(公式 init を先頭に併合済)と箱型・SCENE6 マグを採り直し
cd ~/dev/PARC2026_pre
export PYTHONPATH=$HOME/dev/LIBERO-plus MUJOCO_GL=glfw
setopt nullglob
say() { echo "$(date '+%m/%d %H:%M') $*" }
BOX=(A_LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray A_LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray A_LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray E_LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray A_LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket E_KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet)
OFF=(A_LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray A_LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate A_LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate A_STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf)
MUG=(A_LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate E_LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate E_LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate A_KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove)
say "(a) 箱型 init を小さい yaw で作り直し(4 分割)"
mkdir -p work/t3_pool_init_synth_bak
for t in $BOX; do [ -f work/t3_pool_init_synth/$t.pruned_init ] && cp work/t3_pool_init_synth/$t.pruned_init work/t3_pool_init_synth_bak/$t.yawfull.pruned_init; done
pids=()
for i in 1 2 3 4; do
  lst=$(printf "%s\n" $BOX | awk -v i=$i 'NR%4==i%4' | paste -sd, -); [ -z "$lst" ] && continue
  venv/bin/python work/make_init_synth.py --n 100 --tries 600 --drop 0.003 --seed $((600+i)) --tasks "$lst" --out work/t3_pool_init_synth < /dev/null > work/logs/init_synth_g$i.log 2>&1 &
  pids+=($!); sleep 2
done
for p in $pids; do wait $p; done
grep -hE "^\[[0-9]+/" work/logs/init_synth_g*.log | cut -c1-110
say "(b) 採り直し(配布 4 + 箱型 6 + マグ 4、6 並列、100 配置)"
venv/bin/python - <<'PY'
import json
from pathlib import Path
p=Path("work/pool_t3_synth/CHOSEN.json"); m=json.loads(p.read_text())
ts="""A_LIVING_ROOM_SCENE3_pick_up_the_butter_and_put_it_in_the_tray A_LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray A_LIVING_ROOM_SCENE4_pick_up_the_salad_dressing_and_put_it_in_the_tray E_LIVING_ROOM_SCENE4_pick_up_the_chocolate_pudding_and_put_it_in_the_tray A_LIVING_ROOM_SCENE2_pick_up_the_milk_and_put_it_in_the_basket E_KITCHEN_SCENE10_put_the_butter_at_the_front_in_the_top_drawer_of_the_cabinet A_LIVING_ROOM_SCENE3_pick_up_the_alphabet_soup_and_put_it_in_the_tray A_LIVING_ROOM_SCENE5_put_the_red_mug_on_the_left_plate A_LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate A_STUDY_SCENE4_pick_up_the_book_on_the_left_and_place_it_on_top_of_the_shelf A_LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate E_LIVING_ROOM_SCENE5_put_the_red_mug_on_the_right_plate E_LIVING_ROOM_SCENE5_put_the_white_mug_on_the_left_plate A_KITCHEN_SCENE8_put_the_right_moka_pot_on_the_stove""".split()
Path("work/pool_t3_synth_bak").mkdir(exist_ok=True)
for t in ts:
    f=Path(f"work/pool_t3_synth/{t}__off.npz")
    if f.exists(): f.rename(Path("work/pool_t3_synth_bak")/f"{t}__off.night5.npz")
    m[t]={"config":None,"harvested":False}
p.write_text(json.dumps(m, indent=2, ensure_ascii=False)); print("  対象", len(ts), "を未採取に(旧版は pool_t3_synth_bak)")
PY
ONLY=$(printf "%s," $BOX $OFF $MUG)
pids=()
for i in 1 2 3 4 5 6; do
  sd=work/logs/s6shard$i; mkdir -p $sd; cp work/pool_t3_synth/CHOSEN.json $sd/CHOSEN.json; echo '{}' > $sd/grasp_poses.json
  HS_CONFIGS=synth venv/bin/python work/harvest_search.py --inits 100 --probe-pass 2 --init-dir work/t3_pool_init_synth \
    --only "$ONLY" --out work/pool_t3_synth --shard $i/6 --state-dir $sd < /dev/null > work/logs/s6harvest_s$i.log 2>&1 &
  pids+=($!); sleep 6
done
for p in $pids; do wait $p; done
venv/bin/python - <<'PY'
import json, glob, numpy as np
from pathlib import Path
p=Path("work/pool_t3_synth/CHOSEN.json"); m=json.loads(p.read_text())
for f in sorted(glob.glob("work/logs/s6shard*/CHOSEN.json")):
    for k, v in json.loads(Path(f).read_text()).items():
        if v.get("harvested") or k not in m: m[k] = v
p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
# 採れなかったものは night5 版を戻す
bak=Path("work/pool_t3_synth_bak")
for b in bak.glob("*__off.night5.npz"):
    t=b.name.replace("__off.night5.npz","")
    if not Path(f"work/pool_t3_synth/{t}__off.npz").exists():
        import shutil; shutil.copy2(b, Path(f"work/pool_t3_synth/{t}__off.npz")); m[t]={"config":"night5","harvested":True}; print("  戻した:", t[:60])
p.write_text(json.dumps(m, indent=2, ensure_ascii=False))
L=[]; nt=0
for f in glob.glob("work/pool_t3_synth/*.npz"):
    z=np.load(f, allow_pickle=True); ls=[len(z[k]) for k in z.files if k.startswith("action_")]; L+=ls; nt+=1
L=np.array(L); print(f"  プール: {nt} タスク {len(L)} 本 / 長さ中央 {int(np.median(L))} p90 {int(np.percentile(L,90))}")
PY
grep -h "本採取" work/logs/s6harvest_s*.log | sed -E 's/\(経過.*//' | cut -c1-110
say "NIGHT6_DONE"
