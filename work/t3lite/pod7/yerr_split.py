# 測定用: c7y_ho の向きの誤差を摂動の成分ごと(背景=机の模様/照明・視点・ノイズ)に分ける。本/モカ
import sys, glob, json, re, collections, numpy as np, torch
sys.path.insert(0, "work/t3lite"); import yaw_net as YN
ref = "work/t3sub_s6q_ft23b/model_weights/yaw.pt"; enc = YN.Enc(ref, "cpu")
ck = torch.load(sys.argv[3], map_location="cpu", weights_only=False); m = YN.YawNet(ck["d"]); m.load_state_dict(ck["net"]); m.eval()
R = []
for f in sorted(glob.glob(sys.argv[1] + "/*.npz")):
    z = np.load(f, allow_pickle=True); me = json.loads(str(z["meta"]))
    if not re.search(sys.argv[2], me.get("obj_name") or "") or me.get("yaw") is None: continue
    rc = me["pix_rowcol"]["obj"]
    if not (4 <= rc[0] < 124 and 4 <= rc[1] < 124 and me["pix_depth"]["obj"] > 0): continue
    g = torch.as_tensor(((np.asarray(me["world"]["obj"], np.float32) - YN.GMU) / YN.GSD)[None])
    with torch.no_grad(): y = m(enc(z["image"][None]), g)[0].numpy()
    pred = np.degrees(np.arctan2(y[1], y[0])) / 2 - 90; d = abs((pred - me["yaw"] + 90) % 180 - 90)
    c = me["cond"].split("|"); v = me["view"]
    R.append((d, "照明" if "light" in c[0] else "模様", "視点そのまま" if (abs(v[0]) < 1 and abs(v[1]) < 1 and abs(v[2] - 100) < 1) else "視点ずれ", "移動0" if (abs(v[3]) < 1 and abs(v[4]) < 1) else "移動あり", int(c[-1][1:]) // 16, float(pred) % 180, me["yaw"] % 180))
print("枚", len(R), "25 度超", sum(r[0] >= 25 for r in R))
for i, nm in ((1, "背景"), (2, "視点の回転・距離"), (3, "視点の移動"), (4, "ノイズの番号/16")):
    C = collections.defaultdict(list)
    for r in R: C[r[i]].append(r[0])
    print(nm, {k: "%d/%d 中央 %.0f" % (sum(x >= 25 for x in v), len(v), np.median(v)) for k, v in sorted(C.items(), key=str)})
C = collections.defaultdict(list)
for r in R: C[(r[1], r[2])].append(r[0])
print("背景×視点", {k: "%d/%d 中央 %.0f" % (sum(x >= 25 for x in v), len(v), np.median(v)) for k, v in sorted(C.items())})
print("答えの分布(10 度刻み)", np.histogram([r[5] for r in R], bins=18, range=(0, 180))[0].tolist()); print("正解の分布", np.histogram([r[6] for r in R], bins=18, range=(0, 180))[0].tolist())
