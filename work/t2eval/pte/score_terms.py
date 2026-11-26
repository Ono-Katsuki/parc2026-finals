import numpy as np, json, glob, os, math
def M(f):
    z=np.load(f,allow_pickle=True); m=json.loads(str(z['meta'])); e=m['episodes'][0]; s=z['state_0']; p=s[:,:3]
    j=np.linalg.norm(np.diff(p,3,axis=0)/0.05**3,axis=1); q=s[:,3:7]/np.linalg.norm(s[:,3:7],axis=1,keepdims=True)
    return dict(ok=bool(e['success']) and not bool(e['collided']),steps=e['steps'],aj=j.mean(),rj=math.sqrt((j**2).mean()),mx=j.max(),opl=(2*np.arccos(np.abs((q[1:]*q[:-1]).sum(1)).clip(0,1))).sum(),cpl=np.linalg.norm(np.diff(p,axis=0),axis=1).sum(),sp=e.get('sparc') if e.get('sparc') is not None else float('nan'))
K=['steps','aj','rj','mx','cpl','opl','sp']
def cmp(n,a,b):
    A={os.path.basename(f):M(f) for f in glob.glob(a+'/*.npz')}
    B={k:M(b+'/'+k) for k in A if os.path.exists(b+'/'+k)}
    s=[k for k in A if k in B and A[k]['ok'] and B[k]['ok']]
    print(n,'両方成功',len(s))
    for k in K:
        x=np.median([A[t][k] for t in s]); y=np.median([B[t][k] for t in s]); print(f'  {k:6s} 素 {y:8.3f}  te {x:8.3f}  {100*(x/y-1):+.1f}%')
def one(n,d):
    F=[M(f) for f in glob.glob(d+'/*.npz')]; s=[r for r in F if r['ok']]
    print(n,'成功',len(s),'/',len(F),' '.join(f"{k} {np.median([r[k] for r in s]):.3f}" for k in K))
cmp('T1','work/t2eval/res_pteT1w10','work/t2eval/res_r3t1ms4c14000_t1')
cmp('T2','work/t2eval/res_pteT2w10','work/t2eval/res_r3t2m4c41000')
print('--- 参考(課題は別物)')
one('π T1 素 400','work/t2eval/res_r3t1ms4c14000_t1'); one('π T2 素 400','work/t2eval/res_r3t2m4c41000')
for d in ['bj','bj_t2','te1','t2te1','gvSS','gvP1']:
    p='work/eval_te_'+d
    if glob.glob(p+'/*.npz'): one('OFT '+d,p)
