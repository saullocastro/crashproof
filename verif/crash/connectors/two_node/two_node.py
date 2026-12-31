r"""Two-node connectors (CONN3D2) of Abaqus/Explicit against crashproof.explicit.connector

    python two_node.py deck two.inp           # one deck with all cases (Abaqus/Explicit, double=both, about a second)
    abaqus python read_odb.py two             # histories of two.odb -> two.json
    python two_node.py compare two.json       # largest differences of displacement and angular velocity, relative to the peak

Units kg, m, s. In each case node a turns at a prescribed constant rate (or is the mass itself, swap), node b is a mass of 2 with an initial velocity
and, with rotational components, an inertia of 2 and a spin. Results: README.md.
"""
import json
import sys

CASES, A, A2 = [], (4e3, 9e3, 16e3), (400., 900., 1600.)


def case(name, typ='CARTESIAN', ori=None, K=(4e3, 4e3, 4e3), C=None, integ=None, off=(0, 0, 0), wa=(0, 0, 0), swap=0, vb=(1., 2., 3.), wb=None):
    CASES.append(dict(locals()))


case('ISO'); case('ISOTURN', wa=(3.,5.,-4.)); case('ANI', K=(4e3,9e3,16e3)); case('ANITURN', K=(4e3,9e3,16e3), wa=(3.,5.,-4.))
case('ANIORI', K=(4e3,9e3,16e3), ori='OB', wa=(3.,5.,-4.)); case('ONE', K=(4e3,None,None))
case('OFF', K=(4e3,9e3,16e3), off=(.3,.4,.5), wa=(3.,5.,-4.)); case('SWAP', K=(4e3,9e3,16e3), swap=1, wb=(3.,5.,-4.))
case('SWAPISO', swap=1, off=(.3,.4,.5), wb=(3.,5.,-4.))
case('DAMP', C=(20.,30.,40.), K=(4e3,9e3,16e3), wa=(3.,5.,-4.)); case('EXPL', K=(4e3,9e3,16e3), wa=(3.,5.,-4.), integ='EXPLICIT')
case('PROJ', typ='PROJECTION CARTESIAN', K=(4e3,9e3,16e3), wa=(3.,5.,-4.), wb=(0,0,0))
case('PROJISO', typ='PROJECTION CARTESIAN', wa=(3.,5.,-4.), wb=(0,0,0))
case('ROT', typ='CARTESIAN, ROTATION', K=(4e3,9e3,16e3,4e3,9e3,16e3), wa=(3.,5.,-4.), wb=(6.,10.,-20.), ori='OB')
case('CARD', typ='CARTESIAN, CARDAN', K=(4e3,9e3,16e3,4e3,9e3,16e3), wa=(3.,5.,-4.), wb=(6.,10.,-20.), ori='OB')
case('ROTISO', typ='ROTATION', K=(None,None,None,9e3,9e3,9e3), C=(None,None,None,10.,10.,10.), wb=(6.,10.,-20.))
case('CARDC', typ='CARTESIAN, CARDAN', K=A+A, C=(20.,30.,40.,20.,30.,40.), wa=(3.,5.,-4.), wb=(6.,10.,-20.), ori='OB')
case('CARDBIG', typ='CARTESIAN, CARDAN', K=A+(400.,900.,1600.), wa=(3.,5.,-4.), wb=(6.,10.,-20.), ori='OB')
case('CARDTOFF', typ='CARTESIAN, CARDAN', K=A+A, off=(.3,.4,.5), wa=(3.,5.,-4.), wb=(6.,10.,-20.), ori='OB')
case('ROTBIG', typ='CARTESIAN, ROTATION', K=A+(400.,400.,400.), C=(None,None,None,8.,8.,8.), wa=(3.,5.,-4.), wb=(6.,10.,-20.), ori='OB')
case('ROTANI', typ='CARTESIAN, ROTATION', K=A+(400.,900.,1600.), wa=(0,0,0), wb=(6.,10.,-20.))
case('DAMPT', C=(20.,30.,40.), K=A, wa=(3.,5.,-4.), ori='OB', off=(.3,.4,.5), integ='EXPLICIT')
case('CARDEX', typ='CARDAN', K=(None,None,None)+A, C=(None,None,None,20.,30.,40.), wb=(6.,10.,-20.), integ='EXPLICIT', ori='OB')


def deck(cases=CASES):
    o = ['*HEADING', 'two-node connectors', '*NODE']
    for i,c in enumerate(cases):
        a,b = 2*i+1,2*i+2; x=5.*i
        o += ['%d, %g,0,0'%(a,x), '%d, %g,%g,%g'%(b,x+c['off'][0],c['off'][1],c['off'][2])]
    o += ['*ORIENTATION, NAME=OB','0.6,0.8,0., -0.48,0.36,0.8','3, 0.']
    for i,c in enumerate(cases):
        n=c['name']; a,b=2*i+1,2*i+2; cn=(b,a) if c['swap'] else (a,b)
        o += ['*ELEMENT, TYPE=CONN3D2, ELSET=C'+n,'%d, %d, %d'%((100+i,)+cn),'*CONNECTOR SECTION, ELSET=C%s, BEHAVIOR=B%s'%(n,n),c['typ']]
        if c['ori']: o += [c['ori']]
        o += ['*CONNECTOR BEHAVIOR, NAME=B%s%s'%(n,', INTEGRATION='+c['integ'] if c['integ'] else '')]
        for kw,v in (('ELASTICITY',c['K']),('DAMPING',c['C'] or ())):
            for k,q in enumerate(v):
                if q is not None: o += ['*CONNECTOR %s, COMPONENT=%d'%(kw,k+1),'%g'%q]
        o += ['*ELEMENT, TYPE=MASS, ELSET=M'+n,'%d, %d'%(200+2*i,b),'%d, %d'%(201+2*i,a),'*MASS, ELSET=M'+n,'2.']
        o += ['*ELEMENT, TYPE=ROTARYI, ELSET=I'+n,'%d, %d'%(300+2*i,b),'%d, %d'%(301+2*i,a),'*ROTARY INERTIA, ELSET=I'+n,'2.,2.,2.'] if c['wb'] else []
    o += ['*NSET, NSET=NB']+['%d'%(2*i+2) for i in range(len(cases))]+['*NSET, NSET=NA']+['%d'%(2*i+1) for i in range(len(cases))]
    o += ['*ELSET, ELSET=CALL']+['%d'%(100+i) for i in range(len(cases))]
    o += ['*INITIAL CONDITIONS, TYPE=VELOCITY']
    for i,c in enumerate(cases):
        o += ['%d, %d, %g'%(2*i+2,k+1,c['vb'][k]) for k in range(3)]
        if c['wb']: o += ['%d, %d, %g'%(2*i+2,k+4,c['wb'][k]) for k in range(3)]
    o += ['*STEP, NLGEOM=YES','*DYNAMIC, EXPLICIT, DIRECT USER CONTROL','2e-5, 0.2','*BOUNDARY, TYPE=VELOCITY']
    for i,c in enumerate(cases):
        o += ['%d, %d, %d, %g'%(2*i+1,k+1,k+1,0) for k in range(3)] + ['%d, %d, %d, %g'%(2*i+1,k+4,k+4,c['wa'][k]) for k in range(3)]
    o += ['*OUTPUT, HISTORY, TIME INTERVAL=0.002','*NODE OUTPUT, NSET=NB','U, V, A, UR, VR','*NODE OUTPUT, NSET=NA','RF, RM, UR','*ELEMENT OUTPUT, ELSET=CALL','CU, CTF, CP, CUR, CTM','*ENERGY OUTPUT','ALLKE, ALLSE, ALLVD, ALLIE, ALLWK, ETOTAL, ALLCD','*END STEP']
    return '\n'.join(o) + '\n'


def run(js, fused, dt):
    cases=[c for c in CASES if not c['typ'].startswith('PROJ')]; allc=CASES; D=json.load(open(js)); n=len(cases); X=np.zeros((2*n,3)); v0=np.zeros((2*n,3)); w0=np.zeros((2*n,3)); I=np.zeros(2*n); B=[]; pr=[]
    for i,c in enumerate(cases):
        a,b=2*i,2*i+1; X[a]=[5.*i,0,0]; X[b]=X[a]+c['off']; v0[b]=c['vb']
        if c['wb']: w0[b]=c['wb']; I[a]=I[b]=2.
        t=c['typ']; rot='cardan' if 'CARDAN' in t else 'rotation' if 'ROTATION' in t else 'none'
        z=lambda q,j: [0. if x is None else x for x in ((list(q or [])+[0.]*6)[:6])[3*j:3*j+3]]
        B.append(Connectors([[b,a] if c['swap'] else [a,b]],z(c['K'],0),z(c['C'],0),z(c['K'],1),z(c['C'],1),rot,OB if c['ori'] else None,name=c['name']))
        pr.append(Prescribed([a],range(6),'velocity',[[0,0,0,*c['wa']]],Amplitude('const')))
    m=CrashModel(X0=X,rot=np.zeros(2*n,bool),blocks=B+[PointInertia(np.nonzero(I)[0],2.)],prescribed=pr,v0=v0,w0=w0,added_mass=np.full(2*n,2.),T=.2,dt_factor=.9)
    if fused: assert fuse_lines(m)[0]==n
    s=CrashSolver(m); d0=s.next_dt(); U=[]; W=[]; tr=np.array([p[0] for p in D['Node PART-1-1.2|U1']]); k=int(round(.002/dt)); t0=time.time()
    e0=s.E['ALLKE']
    for i in range(int(round(.2/dt))):
        s.step(dt)
        if (i+1)%k==0: U.append(s.u.numpy().copy()); W.append((s.w+.5*dt*s.wdot).numpy().copy())
    err={}
    for i,c in enumerate(cases):
        j=2*[q['name'] for q in allc].index(c['name'])+2
        r=np.array([[p[1] for p in D['Node PART-1-1.%d|U%d'%(j,q)]] for q in (1,2,3)]).T[1:101]
        e=np.abs(np.array(U)[:len(r),2*i+1]-r).max()/np.abs(r).max(); ew=0
        if c['wb']:
            r=np.array([[p[1] for p in D['Node PART-1-1.%d|VR%d'%(j,q)]] for q in (1,2,3)]).T[1:101]; ew=np.abs(np.array(W)[:len(r),2*i+1]-r).max()/np.abs(r).max()
        err[c['name']]=(e,ew)
    E=s.E
    return err,s,dict(dt=d0,sec=time.time()-t0,bal=(E['ALLKE']+E['ALLIE']-E['ALLWK']-e0)/e0)


if __name__ == '__main__':
    if sys.argv[1] == 'deck':
        open(sys.argv[2], 'w').write(deck())
    else:
        import numpy as np, torch
        from crashproof.explicit.connector import Connectors, PointInertia
        from crashproof.explicit.fused_line import fuse_lines
        from crashproof.explicit.model import CrashModel, Prescribed, Amplitude
        from crashproof.explicit.solver import CrashSolver
        import time
        OB = np.array([[.6, .8, 0], [-.48, .36, .8], [.64, -.48, .6]])
        for k, (e, w) in run(sys.argv[2], True, 2.5e-5)[0].items():
            print('%-9s displacement %.1e  angular velocity %.1e' % (k, e, w))
