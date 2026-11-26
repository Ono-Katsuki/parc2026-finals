"""★ 11/21 頭の「離す」面を机上で読む(sim も Qwen も回さない)。記録した軌跡(手先の位置・向き)に沿って、頭の入力を本当の位置から組み立て直し、頭の出力(z の指令・指)を記録の指令と並べる。
   読みが正確だったとしたら頭は何を出すか → 記録と合えば仕組みは頭の入力の作り(下の切り ZL+3cm など)、合わなければ読みのずれが原因。
   組み立ては policy_server.py l.375-386 と同じ(持っている間: oh = e + off、oh z ≥ ZL + .03)。分からない値(指幅 w・ZL の読みのずれ dZL・置き場の高さのずれ dT)は引数で振る。
   usage: rel_probe.py <tj の npz> <json(同じ run の shard)> [w=.004] [dZL=0] [dT=0] [floor=.03]"""
import json, sys, math, numpy as np, torch, torch.nn as nn
f, jf = sys.argv[1], sys.argv[2]; w = float(sys.argv[3]) if len(sys.argv) > 3 else .004; dZL = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0; dT = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0; FL = float(sys.argv[6]) if len(sys.argv) > 6 else .03; HX = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0   # HX: 置く時の水平のずれを何倍にして頭に見せるか(0 = 真上にいることにする)
K = torch.load("work/t3sub_kzps/model_weights/head.pt", weights_only=False, map_location="cpu"); h = int(K["hidden"])
head = nn.Sequential(nn.Linear(int(K["d_in"]), h), nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 7)).eval(); head.load_state_dict(K["net"]); mu = torch.as_tensor(K["mu"]); sd = torch.as_tensor(K["sd"])
z = np.load(f, allow_pickle=True); T = z["traj"]; P = T[:, :3]; Q = T[:, 3:7]; A = T[:, 14:21]; name = f.split("/")[-1][:-4]; task, ep = name.rsplit("_ep", 1)
r = [x for x in json.load(open(jf)) if x["task"] == task and x["ep"] == int(ep)][0]; o0 = np.array(r["obj0"]); tg = np.array(r["tgt0"]) + [0, 0, dT]
n = name.lower().replace("_", " "); obj = n.split("put the ")[-1].split(" on ")[0] if "put the " in n else n
rim = (0.044, 0.139) if "red mug" in obj else (0.049, 0.103) if "yellow" in obj and "mug" in obj else (0.047, 0.110) if "mug" in obj else (0.040, 0.035) if "white bowl" in obj else (0.053, 0.052) if ("bowl" in obj or "plate" in obj) else None
bow = np.array([rim[0] / .05, rim[1] / .1] if rim else [0.0, 0.0], np.float32)
g = A[:, 6] > 0; c0 = int(np.argmax(g)); o1 = len(g) - int(np.argmax(g[::-1])); tg0 = c0 + 12   # 閉じ始め・最後に閉じている step の次・持ったとみなす step
off = o0 - P[min(tg0, len(P) - 1)]; ZL = float(o0[2]) + dZL
if HX != 1.0:   # 離す直前の「物 − 置き場」の水平のずれを HX 倍にする(置き場の点をずらす)
    dxy = (P[o1 - 1] + off - tg)[:2]; tg = tg + np.r_[dxy * (1 - HX), 0.0]   # 掴んだ時の「物 − 手」(物は掴むまで動いていないとして)
print(f"{name[:70]}  物 {obj}・縁 {rim}・物の高さ − 置き場 {100 * (o0[2] - tg[2]):+.1f} cm・掴む step {c0}・離す step {o1}・手 − 物 z {-100 * off[2]:.1f} cm  [w {w} dZL {dZL} dT {dT} 下の切り {FL}]")
pa = None; out = []
for t in range(tg0, min(o1 + 6, len(P))):
    e = P[t]; q = Q[t]; qw = float(np.clip(q[3], -1, 1)); den = math.sqrt(max(1 - qw * qw, 0)); aa = np.zeros(3) if den < 1e-8 else q[:3] * 2 * math.acos(qw) / den
    oh = e + off; ohz = oh[2]; oh[2] = max(oh[2], ZL + FL); r0 = oh - e; r1 = tg - e; dz = float(P[t][2] - P[t - 1][2])
    st = np.r_[np.zeros(3), aa, [w, -w]]
    x = np.concatenate([st, r0, r1, np.clip(r0 / .03, -1, 1), np.clip(r1 / .03, -1, 1), np.clip(r0 / .012, -1, 1), o0 - e, tg - e,
                        [ZL - e[2], 0.0, np.tanh((w - .004) * 1000), np.tanh((w - .036) * 1000), 0.0, np.clip(dz * 1000, -1, 1)], bow, [1.0, 1.0, 1.0], np.zeros(4)]).astype(np.float32)
    with torch.no_grad(): y = head((torch.as_tensor(x) - mu) / sd).numpy()
    out.append((t, e[2], ohz - tg[2], oh[2] - tg[2], float(np.linalg.norm((oh - tg)[:2])), y[2], y[6], A[t][2], A[t][6], y[0], y[1], A[t][0], A[t][1]))
ev = max(1, len(out) // 28)
print("  step  手 z[cm]  物 − 置き場 z(切る前 / 切った後)[cm]  水平[cm]   頭の z の指令 / 指    記録の z の指令 / 指")
for o in out[::ev]: print(f"  {o[0]:4d}  {100 * o[1]:6.1f}   {100 * o[2]:+6.1f} / {100 * o[3]:+6.1f}   {100 * o[4]:5.1f}    {o[5]:+.3f} / {'閉' if o[6] > 0 else '開'}({o[6]:+.2f})     {o[7]:+.3f} / {'閉' if o[8] > 0 else '開'}   頭 xy {o[9]:+.2f} {o[10]:+.2f}・記録 xy {o[11]:+.2f} {o[12]:+.2f}")
fo = [o for o in out if o[6] <= 0]
print(f"  机上の頭が最初に開く step: {fo[0][0] if fo else '開かない'}(記録は {o1})・その時の 物 − 置き場 {100 * fo[0][2] if fo else float('nan'):+.1f} cm")
