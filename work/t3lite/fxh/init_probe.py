#!/usr/bin/env python3
"""★ 11/22 物差しの初期状態を 1 本ずつ見る(方策なし): 物の位置・引き出しの開き・俯瞰の絵。
   usage: init_probe.py <bddl の dir> <init の dir> <出力 dir> <課題名の一部...>   印 INIT_PROBE_DONE"""
import sys, re, glob, numpy as np, torch
from pathlib import Path
from PIL import Image
from libero.libero.envs import OffScreenRenderEnv
np.set_printoptions(precision=3, suppress=True)
bd, idr, out = sys.argv[1:4]; Path(out).mkdir(parents=True, exist_ok=True)
for b in sorted(glob.glob(bd + "/*.bddl")):
    st = Path(b).stem
    if not any(k in st for k in sys.argv[4:]): continue
    text = open(b).read(); ip = Path(idr) / f"{st}.pruned_init"
    if not ip.exists(): print("init 無し", st); continue
    inits = torch.load(ip, weights_only=False)
    env = OffScreenRenderEnv(bddl_file_name=b, camera_heights=256, camera_widths=256); env.reset(); s = env.sim; m = s.model
    gr = re.search(r"\(:goal(.*?)\n\s*\)\s*\n", text, re.S); gm = re.findall(r"\(On\s+([A-Za-z0-9_]+)\s+([A-Za-z0-9_]+)\s*\)", gr.group(1)) if gr else []
    lang = re.search(r"\(:language ([^)]*)\)", text); print(f"{st}\n  指示: {lang.group(1) if lang else ''}\n  goal: {gr.group(1).strip()[:200] if gr else ''}")
    for ep in range(min(2, len(inits))):
        s.set_state_from_flattened(np.asarray(inits[ep])); s.forward()
        for _ in range(10): obs, _, _, _ = env.step(np.zeros(7))
        print(f"  init {ep}: " + " ".join(f"{k[:-4]}={np.round(obs[k], 3)}" for k in obs if k.endswith("_pos") and not k.startswith("robot0") and "_to_robot0" not in k))
        for j in range(m.njnt):
            n = m.joint_id2name(j) or ""
            if "cabinet" in n or "drawer" in n or "microwave" in n: print(f"     関節 {n} = {s.data.qpos[m.jnt_qposadr[j]]:.3f}")
        for o, r in gm:
            try: print(f"     目標 {r} = {np.round(s.data.get_site_xpos(r), 3)}")
            except Exception: pass
        Image.fromarray(np.concatenate([obs["agentview_image"][::-1], obs["robot0_eye_in_hand_image"][::-1]], 1)).save(f"{out}/{st[:80]}_i{ep}.png")
    env.close()
print("INIT_PROBE_DONE")
