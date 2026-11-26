# 測定用: c7y_ho の本の画 1 枚ずつ、向きの誤差を cond(背景/視点/ノイズ)・視点のずれと並べる
import sys, glob, json, re, collections, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import yaw_net as YN
ref = "work/t3sub_s6q_ft23b/model_weights/yaw.pt"; enc = YN.Enc(ref, "cpu"); ck = torch.load(ref, map_location="cpu", weights_only=False); m = YN.YawNet(ck["d"]); m.load_state_dict(ck["net"]); m.eval()
R = []
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    z = np.load(f, allow_pickle=True); me = json.loads(str(z["meta"]))
    if not re.search(sys.argv[2], me.get("obj_name") or "") or me.get("yaw") is None: continue
    rc = me["pix_rowcol"]["obj"]; ins = 4 <= rc[0] < 124 and 4 <= rc[1] < 124 and me["pix_depth"]["obj"] > 0
    im = z["image"]; g = torch.as_tensor(((np.asarray(me["world"]["obj"], np.float32) - YN.GMU) / YN.GSD)[None])
    with torch.no_grad(): y = m(enc(im[None]), g)[0].numpy()
    pred = (np.degrees(np.arctan2(y[1], y[0])) / 2 - 90); d = (pred - me["yaw"] + 90) % 180 - 90
    R.append((me["task"][:34], me["init"], me["cond"], round(me["yaw"], 1), round(float(pred) % 180, 1), round(float(d), 1), ins, [round(float(t), 1) for t in rc], me["view"] if not isinstance(me["view"], dict) else me["view"], f.split("/")[-1][-40:]))
e = np.array([abs(r[5]) for r in R]); ins = np.array([r[6] for r in R]); print("全", len(R), "内", int(ins.sum()), "| 内の 25 度超", int((e[ins] >= 25).sum()), "外の 25 度超", int((e[~ins] >= 25).sum()))
C = collections.defaultdict(list)
for r in R:
    if r[6]: C[(r[2].split("|")[-1] if "|" in r[2] else r[2])[:12]].append(abs(r[5]))
print("ノイズ・視点の印ごと(末尾の欄):", {k: "%d/%d" % (sum(x >= 25 for x in v), len(v)) for k, v in sorted(C.items())})
T = collections.defaultdict(list)
for r in R:
    if r[6]: T[r[0]].append(r[5])
for k, v in T.items(): print(k, [int(x) for x in v])
for r in R[:14]: print(r)
