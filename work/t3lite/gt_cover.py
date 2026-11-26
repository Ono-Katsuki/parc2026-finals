"""★ 11/10 Qwen の位置当ての網羅: t3_train の全 133 課題(u55 も。ユーザー方針: 課題は学習から抜かず初期状態で分ける)を、
   順方向の終わりの状態 + ずらし(ENDS_ALL、mini16/u0 と同じ作り方)の init で 1 課題 N 枚。E 型(物の上へ置く)も置き場所 = その物の位置を正解に入れる(eval_t3_policy の書き出しは領域だけで E 型は null だった)。
   評価 init(work/t3_u55_init)と掴む物の位置が 1cm 以内の画面は除外。--u40 は評価 init そのもの(試験用・E 型の置き場所の正解つき)。
   usage: python gt_cover.py --out work/t3lite/gt_cover --n 16 [--shard k/n] [--u40]"""
import sys, os, json, re, glob
os.environ["ENDS_ALL"] = "1"
sys.argv, _av = [sys.argv[0]], sys.argv; sys.path.insert(0, "work/t3lite"); import mini_dagger as M; sys.argv = _av
import numpy as np, torch
from pathlib import Path
from robosuite.utils.camera_utils import get_camera_transform_matrix, project_points_from_world_to_camera
A = sys.argv; arg = lambda k, d: A[A.index(k) + 1] if k in A else d
OUT = Path(arg("--out", "work/t3lite/gt_cover")); OUT.mkdir(parents=True, exist_ok=True); N = int(arg("--n", 16)); k_, n_ = [int(v) for v in arg("--shard", "0/1").split("/")]; U40 = "--u40" in A
B = json.load(open("work/t3_train/BENCH.json")); names = [l.strip() for l in open("work/evalcfg/t3_u40.txt") if l.strip()] if U40 else sorted(B)
tot = skip = 0
bad = 0
def one(n):
    global skip
    bp = Path("work/t3_u55" if U40 else "work/t3_train") / f"{n}.bddl"; ip = Path("work/t3_u55_init") / f"{n}.pruned_init"; ev = torch.load(ip, weights_only=False) if ip.exists() else None
    sc = M.Scene(bp, ev if U40 else None); lang = re.search(r"\(:language\s+(.*?)\)", sc.text, re.S).group(1).strip(); E0 = []
    if not U40 and ev is not None:   # 評価 init での掴む物の位置(除外の物差し)
        s2 = M.Scene(bp, ev)
        for ep in (0, 1): s2.reset(ep); E0.append(s2.o0.copy())
        s2.env.close()
    if not U40 and not sc.ends: print("順方向の終わりの状態なし(bddl の乱数配置で作る)", n, flush=True)
    made = 0
    for ep in ((0, 1) if U40 else range(1000, 1000 + 4 * N)):   # ★ 除外・配置失敗で減った分は先の番号で補う(最大 4N 回)
        if made >= N: break
        if (OUT / f"{n[:120]}_ep{ep}.npz").exists(): made += 1; continue
        try: sc.reset(ep)
        except Exception as ex: print("  配置できず", ep, type(ex).__name__, flush=True); continue
        o = sc.o; im = np.asarray(o["agentview_image"]); h, w = im.shape[:2]
        if any(np.linalg.norm((sc.o0 - e0)[:2]) < .01 for e0 in E0): skip += 1; continue
        Mx = get_camera_transform_matrix(sc.env.sim, "agentview", h, w); pts = {"obj": np.asarray(sc.o0, np.float64), "eef": np.asarray(o["robot0_eef_pos"], np.float64)}
        if sc.tgt is not None: pts["tgt"] = np.asarray(sc.tgt, np.float64)
        pix = {k: project_points_from_world_to_camera(v[None], Mx, h, w)[0].tolist() for k, v in pts.items()}
        np.savez_compressed(OUT / f"{n[:120]}_ep{ep}.npz", image=im, wrist=np.asarray(o["robot0_eye_in_hand_image"]),
                            meta=json.dumps({"task": n, "ep": ep, "instruction": lang, "obj_name": sc.obj, "region": sc.region, "pix_rowcol": pix, "world": {k: v.tolist() for k, v in pts.items()}}))
        made += 1
    print(f"{n[:70]} {made} 枚 | 累計 {tot + made} 除外 {skip}", flush=True); sc.env.close(); return made

for n in names[k_::n_]:
    have = len(glob.glob(str(OUT / f"{glob.escape(n[:120])}_ep*.npz")))
    if have >= (2 if U40 else N): tot += have; continue   # ★ 続きから(済んだ課題は場面を作らない)
    try: made = one(n)
    except Exception as ex: print("生成できず", n[:70], type(ex).__name__, str(ex)[:80], flush=True); bad += 1; continue
    tot += made
print("GT_COVER_DONE", tot, "除外", skip, "生成できず", bad, flush=True)
