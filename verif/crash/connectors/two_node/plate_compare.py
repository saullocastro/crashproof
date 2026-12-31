r"""The falling plate with a mass on a connector (plate_deck.py) against Abaqus/Explicit: python plate_compare.py DIR with plate.inp and plate.json"""
import sys, time, json, numpy as np, torch, warnings
warnings.simplefilter('ignore')
from crashproof.explicit.from_abaqus import model_from_abaqus
from crashproof.explicit.fused_shell import fuse_model
def fuse_all(m):
    from crashproof.explicit.fused_contact import fuse_contacts
    from crashproof.explicit.fused_rigid import fuse_rigid
    fuse_model(m); fuse_contacts(m); fuse_rigid(m)
from crashproof.explicit.solver import CrashSolver
def ours(inp, fused=True, dt=1e-4, **kw):
    m=model_from_abaqus(inp); 
    if fused: fuse_all(m)
    s=CrashSolver(m,**kw); n=int(m.abaqus.node_sets['NSEAT'][0]); con=next(b for b in m.blocks if 'Connectors' in type(b).__name__)
    R=[]; nx=0.; t0=time.time(); dts=[]
    while s.t<m.T*(1-1e-12):
        s.step(); dts.append(s.dt_prev)
        if s.t>=nx*(1-1e-9): nx+=dt; R.append([s.t,*s.a[n].tolist(),*s.v[n].tolist(),*s.u[n].tolist(),s.E['ALLKE'],s.E['ALLIE'],s.E['ALLWK'],s.E['ALLCT'],float(con.eint.sum()),float(con.ese.sum())])
    return np.array(R),s,dict(inc=s.inc,sec=round(time.time()-t0,1),dtmin=min(dts),types=[type(b).__name__ for b in m.blocks+m.contacts+m.rigid])
def abq(js):
    D=json.load(open(js)); N='Node PART-1-1.9002|'
    g=lambda k:np.array(D[next(q for q in D if q.endswith(k))]) if not k[0]=='N' else np.array(D[k])
    return {k:np.array(D[N+k]) for k in ('A1','A2','A3','V1','V3','U1','U2','U3')}|{k:np.array(D[next(q for q in D if q.endswith('|'+k))]) for k in ('ALLKE','ALLIE','ALLWK','ALLPD','ETOTAL','CTF1','CTF3')}
if __name__=='__main__':
    d=sys.argv[1]; R,s,i=ours(d+'/plate.inp'); print(i); A=abq(d+'/plate.json')
    for k,c in (('A1',1),('A3',3),('V3',6),('U1',7),('U3',9),('ALLKE',10),('ALLIE',11),('ALLWK',12)):
        y=np.interp(R[:,0],*A[k].T); e=R[:,c]-y
        print('%-6s peak abaqus %11.5g ours %11.5g  rms diff / peak %.2e'%(k,np.abs(y).max(),np.abs(R[:,c]).max(),np.sqrt((e**2).mean())/np.abs(y).max()))
    E0=R[0,10]+R[0,11]-R[0,12]; b=(R[:,10]+R[:,11]+R[:,13]-R[:,12]); print('balance KE+IE+CT-WK drift',(b-b[0])[np.abs(b-b[0]).argmax()]/b[0],'abaqus ETOTAL drift',np.ptp(A['ETOTAL'][:,1])/A['ETOTAL'][0,1])
    e=R[:,14]; print('connector energy: peak',e.max(),'eint-ese',np.abs(R[:,14]-R[:,15]).max()/e.max())
