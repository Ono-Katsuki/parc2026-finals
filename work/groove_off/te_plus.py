"""10/13 平均化の上に重ねる後処理を記録した予測で比べる。
 te: 今の平均化 / ema: + 位置 EMA / rh: 毎 step、平均化した「この先 8 step の計画」を GROOVE と同じ二次計画で滑らかにして先頭だけ送る(receding horizon)"""
import glob, numpy as np
Ls=[np.load(f) for tr in ("t1","t2") for f in sorted(glob.glob("work/telog/%s/ep*.npy"%tr)) if np.load(f).shape[0]>5]
M=0.01
def plan(L,t,H=8):
    """時刻 t から先 H step の平均化した計画(各 step を予測している過去チャンクの重み付き平均)"""
    out=[]
    for k in range(H):
        srcs=[s for s in range(max(0,t+k-7),t+1)]
        if not srcs: break
        P=np.stack([L[s][t+k-s] for s in srcs]); w=np.exp(-M*np.arange(len(P))); out.append((P*w[:,None]).sum(0)/w.sum())
    return np.stack(out)
def qp(r,h1,h2,mu,eps):
    H=len(r); D=np.zeros((H,H)); c=np.zeros((H,6))
    for t in range(H):
        D[t,t]=1
        if t>=1: D[t,t-1]=-2
        if t>=2: D[t,t-2]=1
    c[0]=2*h1-h2; c[1]=-h1 if H>1 else 0
    S=np.tril(np.ones((H,H))); W=np.eye(H)*mu
    v=np.linalg.solve(D.T@D+S.T@W@S, D.T@c+S.T@W@S@r[:,:6])
    dev=np.abs(np.cumsum(v-r[:,:6],axis=0)).max()
    if dev>eps: v=r[:,:6]+(v-r[:,:6])*(eps/dev)
    return v
def run(L,mode,mu=1.0,eps=0.15,al=0.7):
    out=[];rot=None;pe=None
    for t in range(len(L)):
        p=plan(L,t); a=p[0].copy(); a[6]=np.sign(a[6]) if a[6]!=0 else L[t,0,6]
        if mode=="rh" and len(out)>=2 and len(p)>=3:
            v=qp(p,out[-1][:6],out[-2][:6],mu,eps); a[:6]=v[0]
        if mode=="ema" and pe is not None: a[:3]=al*a[:3]+(1-al)*pe
        pe=a[:3].copy()
        if rot is not None: a[3:6]=0.5*a[3:6]+0.5*rot
        rot=a[3:6].copy(); out.append(a)
    return np.stack(out)
for name,kw in (("平均化",dict(mode="te")),("+位置EMA0.7",dict(mode="ema",al=0.7)),("+位置EMA0.5",dict(mode="ema",al=0.5)),
                ("+先読みQP μ1",dict(mode="rh",mu=1.0)),("+先読みQP μ0.3",dict(mode="rh",mu=0.3,eps=0.3)),("+先読みQP μ0.1",dict(mode="rh",mu=0.1,eps=0.3))):
    sm=[];lag=[]
    for L in Ls:
        A=run(L,**kw); sm.append(np.linalg.norm(np.diff(A[:,:3],2,axis=0),axis=1)); lag.append(np.linalg.norm(A[:,:3]-L[:,0,:3],axis=1))
    sm=np.concatenate(sm); lag=np.concatenate(lag)
    print(f"{name:14s} 並進2階差 平均 {sm.mean():.4f} rms {np.sqrt((sm**2).mean()):.4f} | 遅れ {lag.mean():.3f}")
