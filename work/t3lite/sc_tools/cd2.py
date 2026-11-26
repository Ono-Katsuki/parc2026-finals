# 通しの最初の画ごとに、視点の網 6 と 7 の読みと物の逆投影のずれを並べる(測定専用)
import sys, json, glob, numpy as np, torch
DIRS = sys.argv[1:]
def load(ck):
    sys.argv = ["cam_dir.py", "/nonexistent", ck]
    src = open("work/t3lite/cam_dir.py").read().split("rows = []")[0]; g = {}; exec(compile(src, "cam_dir_head", "exec"), g); return g
A = load("work/t3lite/cam_net6.pt"); B = load("work/t3lite/cam_net7.pt")
for d in DIRS:
    for f in sorted(glob.glob(d + "/*.npz")):
        z = np.load(f, allow_pickle=True); m = json.loads(str(z["meta"])); im = z["image"]; o = []
        for g in (A, B):
            with torch.no_grad(): y = g["net"](torch.as_tensor(np.ascontiguousarray(im)).permute(2, 0, 1)[None].float() / 255)[0].numpy()
            CM, pr = g["camm"](y); w = m["world"]["obj"]; row, col = m["pix_rowcol"]["obj"][:2]
            e = float(np.linalg.norm(g["back"](CM, col, row, w[2]) - np.asarray(w[:2])) * 100) if (0 <= row < 128 and 0 <= col < 128) else -1
            o.append((e, pr, g["RM"][int(y[:3].argmax())][:3]))
        if max(o[0][0], o[1][0]) > 3 or o[0][0] < 0: print(f"{m['task'][:58]:58s} ep{m['ep']} 6: {o[0][0]:5.1f}cm {o[0][2]} {o[0][1]} | 7: {o[1][0]:5.1f}cm {o[1][2]} {o[1][1]} | 物の画素 {m['pix_rowcol']['obj']}")
