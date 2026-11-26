import importlib.util, os, sys, glob, numpy as np
sp=importlib.util.spec_from_file_location("te","work/te_srv/policy_server.py"); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
C=m.MyPolicy
def run(L, env):
    old={k:os.environ.get(k) for k in env}; os.environ.update(env)
    o=C.__new__(C); o.instruction="x"; o.torch=type("t",(),{"manual_seed":staticmethod(lambda s:None)})
    it=iter(L); o._infer=lambda obs: next(it)
    o.reset("x"); A=np.stack([o.get_action({}) for _ in range(len(L))])
    for k,v in old.items():
        if v is None: os.environ.pop(k,None)
        else: os.environ[k]=v
    return A
base={"PARC_TE_K":"1","PARC_TE_M":"0.01","PARC_ROT_EMA":"0.5"}
cfg={"平均化":{}, "局面+開閉後8":{"PARC_TE_PHASE":"1","PARC_TE_GNEW":"1","PARC_PH_POST":"8"}, "局面+開閉後15":{"PARC_TE_PHASE":"1","PARC_TE_GNEW":"1","PARC_PH_POST":"15"}, "平均化+上は最新":{"PARC_TE_ZUP":"1","PARC_TE_GNEW":"1"}, "局面+上は最新":{"PARC_TE_PHASE":"1","PARC_TE_GNEW":"1","PARC_TE_ZUP":"1"}, "グリッパ最新":{"PARC_TE_GNEW":"1"}, "局面":{"PARC_TE_PHASE":"1"}, "局面+グリッパ最新":{"PARC_TE_PHASE":"1","PARC_TE_GNEW":"1"}}
Ls=[np.load(f) for tr in ("t1","t2") for f in sorted(glob.glob(f"work/telog/{tr}/ep*.npy")) if np.load(f).shape[0]>5]
for name,e in cfg.items():
    sm=[];lag=[];gd=0
    for L in Ls:
        A=run(L,{**base,**e}); sm.append(np.linalg.norm(np.diff(A[:,:3],2,axis=0),axis=1)); lag.append(np.linalg.norm(A[:,:3]-L[:,0,:3],axis=1)); gd+=int((A[:,6]!=np.sign(L[:,0,6])).sum())
    sm=np.concatenate(sm); lag=np.concatenate(lag)
    print(f"{name:12s} 2階差 平均 {sm.mean():.4f} rms {np.sqrt((sm**2).mean()):.4f} | 遅れ 平均 {lag.mean():.3f} | グリッパが最新と違う step {gd}")
