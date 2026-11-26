import numpy as np,json,glob,sys,math
dt=0.05
def jerk(p):
    v=np.diff(p,axis=0)/dt; a=np.diff(v,axis=0)/dt; j=np.diff(a,axis=0)/dt; n=np.linalg.norm(j,axis=1); return n.mean(), math.sqrt((n**2).mean()), n
def opl(q):
    q=q/np.linalg.norm(q,axis=1,keepdims=True); d=np.abs((q[1:]*q[:-1]).sum(1)).clip(0,1); return (2*np.arccos(d)).sum()
def load(n):
    r={}
    for f in glob.glob(f"work/eval_te_{n}/*.npz"):
        z=np.load(f,allow_pickle=True); m=json.loads(str(z['meta'])); ep=m['episodes'][0]; s=z['state_0']
        aj,rj,jn=jerk(s[:,:3])
        r[m['task_id']]=dict(ok=ep['success'] and not ep['collided'],steps=ep['steps'],aj=aj,rj=rj,opl=opl(s[:,3:7]),cpl=np.linalg.norm(np.diff(s[:,:3],axis=0),axis=1).sum(),sp=ep['sparc'],
            top=np.sort(jn)[-3:].round(0).tolist(), argtop=int(np.argmax(jn)), n=len(s))
    return r
pairs=sys.argv[1:]
for x,y in zip(pairs[::2],pairs[1::2]):
    a,b=load(x),load(y); ks=[k for k in sorted(set(a)&set(b)) if a[k]['ok'] and b[k]['ok']]
    print(f"== {x} vs {y}  両方成功 {len(ks)}")
    for key in ('steps','aj','rj','opl','cpl','sp'):
        va=np.array([a[k][key] for k in ks]); vb=np.array([b[k][key] for k in ks])
        print(f"  {key:5s} 中央 {np.median(va):9.3f} → {np.median(vb):9.3f}   平均 {va.mean():9.3f} → {vb.mean():9.3f}")
    print('  te 側の jerk 最大の位置(step/全長)例:', [(b[k]['argtop'],b[k]['n'],b[k]['top'][-1]) for k in ks[:8]])
