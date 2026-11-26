import glob, json, random
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.family"] = ["Hiragino Sans", "Arial Unicode MS", "sans-serif"]
HF = "work/vision_check/hf_samples"
TASKS = ["pick_up_the_black_bowl_next_to_the_cookie_box_and_place_it_on_the_plate",
         "pick_up_the_tomato_sauce_and_place_it_in_the_basket",
         "put_the_wine_bottle_on_top_of_the_cabinet",
         "open_the_top_drawer_and_put_the_bowl_inside"]
SRC = [("R1 のデータ(π)", [f"{HF}/pool_pi05", "work/dpo_data"], "tab:blue"),
       ("R2 人手再生", ["work/pool_hrep_lp"], "tab:orange"),
       ("R2 R1 自身", ["work/pool_mac_t12", "work/pool_mac_t12_rb"], "tab:green")]
SAME_LAYOUT = {"Light Conditions", "Background Textures", "Sensor Noise", "Camera Viewpoints", "Language Instructions"}
rng = random.Random(0)
fig, axes = plt.subplots(2, len(TASKS), figsize=(5 * len(TASKS), 9))
for c, task in enumerate(TASKS):
    for lab, dirs, col in SRC:
        fs = sum((sorted(glob.glob(f"{d}/{task}*.npz")) for d in dirs), []); rng.shuffle(fs); n = 0
        for f in fs:
            if n >= 14: break
            z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"].item() if z["meta"].shape == () else z["meta"]))
            if m.get("category") not in SAME_LAYOUT: continue
            tid = m.get("task_id", "")
            if not (tid == task or tid.startswith(task + "_")) or "__l" in tid: continue
            for i, e in enumerate(m.get("episodes", [])):
                if not e.get("success") or f"state_{i}" not in z.files: continue
                p = np.asarray(z[f"state_{i}"])[:, :3]; a = np.asarray(z[f"action_{i}"]); g = np.nonzero(a[:, 6] > 0)[0]
                axes[0, c].plot(p[:, 0], p[:, 1], color=col, lw=0.8, alpha=0.6, label=lab if n == 0 else None)
                axes[1, c].plot(p[:, 0], p[:, 2], color=col, lw=0.8, alpha=0.6)
                if len(g):
                    axes[0, c].plot(p[g[0], 0], p[g[0], 1], "o", color=col, ms=4)
                    axes[1, c].plot(p[g[0], 0], p[g[0], 2], "o", color=col, ms=4)
                n += 1; break
    axes[0, c].set_title(task.replace("_", " ")[:48], fontsize=9); axes[0, c].set_xlabel("x"); axes[0, c].set_ylabel("y(上から)")
    axes[1, c].set_xlabel("x"); axes[1, c].set_ylabel("z(横から)"); axes[0, c].legend(fontsize=7); axes[0, c].set_aspect("equal", "datalim")
plt.suptitle("同じ配置の変種(照明・背景・ノイズ・カメラ・言葉)の成功例の手先の経路。● = 最初に閉じた点", fontsize=11)
plt.tight_layout(); plt.savefig("work/vision_check/path_overlay.png", dpi=80); print("saved")
