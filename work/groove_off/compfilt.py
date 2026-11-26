"""10/13 新手法の試算: 遅れ補償つき平均化(相補フィルタ)。平均化の出力 TE_t は滑らかだが古い予測に引かれて遅れる(低周波の偏り)。
最新の予測 N_t は遅れないが step ごとに揺れる(高周波のノイズ)。差 N_t − TE_t を時定数 τ の EMA に通して TE に足す:
  a_t = TE_t + EMA_τ(N_t − TE_t)
差の低周波(= 遅れの偏り)だけを戻し、高周波(= ノイズ)は捨てる。β=1/τ が 0 なら平均化そのもの、1 なら最新そのもの。"""
import glob, numpy as np
Ls=[np.load(f) for tr in ("t1","t2") for f in sorted(glob.glob(f"work/telog/{tr}/ep*.npy")) if np.load(f).shape[0]>5]
M=0.01
def run(L,beta,dims=slice(0,6)):
    out=[];e=None;rot=None
    for t in range(len(L)):
        P=np.stack([L[s][t-s] for s in range(max(0,t-7),t+1)]); w=np.exp(-M*np.arange(len(P))); te=(P*w[:,None]).sum(0)/w.sum()
        n=L[t,0].copy(); d=n-te
        e=d if e is None else (1-beta)*e+beta*d
        a=te.copy(); a[dims]=te[dims]+e[dims]
        a[6]=np.sign(te[6]) if te[6]!=0 else n[6]
        if rot is not None: a[3:6]=0.5*a[3:6]+0.5*rot
        rot=a[3:6].copy(); out.append(a)
    return np.stack(out)
def lagof(A,L):
    # 遅れ: 最新の予測の先頭(=遅れのない参照)との差のうち、低周波(9 step 移動平均)
    d=A[:,:3]-L[:,0,:3]; k=np.ones(9)/9
    lp=np.stack([np.convolve(d[:,i],k,mode='same') for i in range(3)],1)
    return np.linalg.norm(lp,axis=1)
for beta in (0.0,0.05,0.1,0.2,0.3,0.5,1.0):
    sm=[];lg=[]
    for L in Ls:
        A=run(L,beta); sm.append(np.linalg.norm(np.diff(A[:,:3],2,axis=0),axis=1)); lg.append(lagof(A,L))
    print(f"β={beta:<4} 並進 2 階差 {np.concatenate(sm).mean():.4f} | 遅れ(低周波の偏り) {np.concatenate(lg).mean():.4f}")
