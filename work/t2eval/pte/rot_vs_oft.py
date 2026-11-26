import numpy as np, json, glob, os, re, math
def load(d):
    R={}
    for f in glob.glob(d+'/*.npz'):
        z=np.load(f,allow_pickle=True); m=json.loads(str(z['meta'])); e=m['episodes'][0]
        if not e['success'] or e['collided']: continue
        s=z['state_0']; a=z['action_0']; p=s[:,:3]; q=s[:,3:7]/np.linalg.norm(s[:,3:7],axis=1,keepdims=True)
        dq=2*np.arccos(np.abs((q[1:]*q[:-1]).sum(1)).clip(0,1)); dp=np.linalg.norm(np.diff(p,axis=0),axis=1)
        g=a[:len(dq),6]>0
        net=2*np.arccos(np.abs((q[0]*q[-1]).sum()).clip(0,1))
        R[m['task_id']]=dict(steps=e['steps'],opl=dq.sum(),net=net,closed=dq[g].sum(),opn=dq[~g].sum(),still=dq[dp<0.003].sum(),cpl=dp.sum(),aj=np.linalg.norm(np.diff(p,3,axis=0)/0.05**3,axis=1).mean(),sp=e.get('sparc') or float('nan'))
    return R
P=load('work/t2eval/res_r3t1ms4c14000_t1')
O={}
for d in ['bj','bj_b','te1','bte1','base','bbase']:
    O[d]=load('work/eval_te_'+d) if glob.glob('work/eval_te_'+d+'/*.npz') else {}
print('π T1 成功',len(P),{k:len(v) for k,v in O.items()})
for lab,ds in [('OFT 素',['bj','bj_b']),('OFT 平均化',['te1','bte1'])]:
    Q={}
    for d in ds: Q.update(O[d])
    c=[t for t in P if t in Q]
    print(lab,'共通の両方成功',len(c))
    if len(c)<5: continue
    for k in ['steps','opl','net','closed','opn','still','cpl','aj','sp']:
        x=np.median([P[t][k] for t in c]); y=np.median([Q[t][k] for t in c]); print(f'  {k:7s} π {x:7.3f}  {lab} {y:7.3f}  π/OFT {x/y:.2f}')
v=list(P.values()); print('π 全体 姿勢の経路 中央',np.median([r['opl'] for r in v]),'正味',np.median([r['net'] for r in v]),'閉じた間の割合',np.median([r['closed']/r['opl'] for r in v]),'静止中の割合',np.median([r['still']/r['opl'] for r in v]))
