"""★ 11/04 画面の位置 → 3 次元: カメラとロボットの相対位置が場面をまたいで一定か。手先基準の座標 (物 − 手先) と画面の位置から 1 つの射影行列を当てはめ、学習外の u40 で確かめる。
   さらに「物は机の上」と仮定(高さ = 手先 + 一定)して画面の位置だけから水平位置を戻す誤差も測る。"""
import glob, json, numpy as np
def load(d):
    X, U, H, T = [], [], [], []
    for f in glob.glob(f"work/t3lite/{d}/*.npz"):
        m = json.loads(str(np.load(f, allow_pickle=True)["meta"])); W = m["world"]; P = m["pix_rowcol"]; e = np.array(W["eef"])
        for k in ("obj", "tgt"):
            if k in W:
                r, c = P[k]; X.append(np.array(W[k]) - e); U.append([c, 127 - r]); H.append(128); T.append(m["task"])
    return np.array(X), np.array(U, float), T
Xa, Ua, _ = load("gt_train"); Xb, Ub, Tb = load("gt_u40")
def fit(X, U):
    A = []
    for x, u in zip(X, U):
        p = np.r_[x, 1]; A.append(np.r_[p, np.zeros(4), -u[0] * p]); A.append(np.r_[np.zeros(4), p, -u[1] * p])
    return np.linalg.svd(np.array(A))[2][-1].reshape(3, 4)
def proj(P, X):
    h = (P @ np.c_[X, np.ones(len(X))].T).T; return h[:, :2] / h[:, 2:]
P = fit(Xa, Ua); e = np.linalg.norm(proj(P, Xb) - Ub, axis=1); e0 = np.linalg.norm(proj(P, Xa) - Ua, axis=1)
print(f"手先基準の 1 つの射影行列: 学習 {len(Xa)} 点の誤差 中央 {np.median(e0):.1f}px・u40 {len(Xb)} 点 中央 {np.median(e):.1f}px・90% {np.percentile(e, 90):.1f}px")
# 画面の位置 + 高さ(正解の高さ / 一定の高さ)→ 水平位置
def back(P, u, z):
    a = np.array([[P[0,0] - u[0]*P[2,0], P[0,1] - u[0]*P[2,1]], [P[1,0] - u[1]*P[2,0], P[1,1] - u[1]*P[2,1]]])
    b = -np.array([P[0,2]*z + P[0,3] - u[0]*(P[2,2]*z + P[2,3]), P[1,2]*z + P[1,3] - u[1]*(P[2,2]*z + P[2,3])])
    return np.linalg.solve(a, b)
for nm, zf in (("正解の高さ", lambda x: x[2]), ("机の高さ一定(中央値)", lambda x: float(np.median(Xa[:, 2])))):
    d = [np.linalg.norm(back(P, u, zf(x)) - x[:2]) for x, u in zip(Xb, Ub)]
    print(f"  正解の画面位置 + {nm}: 水平の誤差 中央 {np.median(d)*100:.1f}cm・2.5cm 以内 {np.mean(np.array(d) < .025)*100:.0f}%")
print("高さ(手先基準)の分布 cm: 10/50/90%", np.percentile(Xa[:, 2] * 100, [10, 50, 90]).round(1))
for px in (3, 5):
    rng = np.random.default_rng(0); d = [np.linalg.norm(back(P, u + rng.normal(0, px / 1.18, 2), x[2]) - x[:2]) for x, u in zip(Xb, Ub)]
    print(f"  画面の誤差 {px}px(中央)+ 正解の高さ: 水平 中央 {np.median(d)*100:.1f}cm・2.5cm 以内 {np.mean(np.array(d) < .025)*100:.0f}%")
np.save("work/t3lite/cam_P.npy", P)
