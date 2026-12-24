r"""Released beam ends against Abaqus/Standard, adiabatic beams and trusses against Abaqus/Explicit 2023.

``python abqrel.py <dir>`` writes the decks ``relstd`` (portal frame in space, ``*RELEASE``, static, NLGEOM), ``relxpl`` (the same
model with an explicit step and slow loads, for crashproof: Abaqus/Explicit refuses ``*RELEASE``) and ``heat``;
``python abqrel.py <dir> rel|heat`` runs crashproof and prints the comparison with the reference numbers below."""
import os
import sys

import numpy as np

# Abaqus 2023: displacements of the knees and the middle of the girder, reactions of the feet (N, N mm)
U_ABQ = np.array([[4.1892565, 1.1758920, -4.6620254e-2], [4.1579086, 3.2662643, -2.4818682], [4.1272539, 5.3507916, -1.0000678e-1]])
R_ABQ = np.array([[-755.34280, -73.398231, 1501.0140, 23542.401, -232941.93, -16300.021],
                  [-744.65704, -326.60176, 1498.9860, 106215.31, -229867.62, -12955.574]])
M='*MATERIAL, NAME=M\n*ELASTIC\n210000., 0.3\n*DENSITY\n7.85e-9\n'
def frame(step):
    # portal h=300, l=400, 8 elements per member; girder released M1 at S1, M1-T at S2 (set); out-of-plane and vertical loads
    P=[(0,0,0),(0,0,300),(400,0,300),(400,0,0)]; n=[];e=[];k=1; N=8; ids=[]
    corner=[1,1+N,1+2*N,1+3*N]
    for a,b in zip(P[:-1],P[1:]):
        for i in range(N): n.append([p+(q-p)*i/N for p,q in zip(a,b)])
    n.append(P[-1])
    s='*HEADING\nframe\n*NODE\n'+''.join('%d, %g, %g, %g\n'%((i+1,)+tuple(x)) for i,x in enumerate(n))
    s+='*ELEMENT, TYPE=B31, ELSET=ALL\n'+''.join('%d, %d, %d\n'%(i,i,i+1) for i in range(1,3*N+1))
    s+='*ELSET, ELSET=LAST\n%d\n*NSET, NSET=FEET\n1, %d\n*NSET, NSET=KNEE\n%d, %d, %d\n'%(2*N,corner[3],corner[1],corner[1]+N//2,corner[2])
    s+='*BEAM SECTION, ELSET=ALL, MATERIAL=M, SECTION=RECT\n12., 20.\n0., 1., 0.\n'+M
    s+='*RELEASE\n%d, S1, M1\nLAST, S2, M1-T\n'%(N+1)
    load='%d, 1, %%g\n%d, 3, %%g\n%d, 2, %%g\n'%(corner[1],corner[1]+N//2,corner[2])%(1500.,-3000.,400.)
    s+='*BOUNDARY\nFEET, 1, 6\n'
    if step=='std': s+='*STEP, NLGEOM=YES\n*STATIC\n0.25, 1.\n*CLOAD\n'+load+'*NODE PRINT, NSET=KNEE\nU\n*NODE PRINT, NSET=FEET\nRF\n*END STEP\n'
    else: s+='*AMPLITUDE, NAME=A, DEFINITION=SMOOTH STEP\n0., 0., 0.1, 1., 1., 1.\n*STEP\n*DYNAMIC, EXPLICIT\n, 0.13\n*CLOAD, AMPLITUDE=A\n'+load+'*END STEP\n'
    return s
def heat():
    H=('*MATERIAL, NAME=J\n*ELASTIC\n210000., 0.3\n*PLASTIC, HARDENING=JOHNSON COOK\n300., 500., 0.5, 1., 1800., 293.\n*DENSITY\n7.85e-9\n'
       '*SPECIFIC HEAT\n4.5E7\n*INELASTIC HEAT FRACTION\n0.9\n')
    V={1:(5.,0,0,0,0,0),2:(0,0,-5.,0,.2,0),3:(0,0,0,.6,0,0),4:(5.,)}
    s='*HEADING\nheat\n*NODE\n'+''.join('%d, 0., %d, 0.\n%d, 50., %d, 0.\n'%(2*i-1,100*i,2*i,100*i) for i in V)
    s+='*ELEMENT, TYPE=B31, ELSET=B\n1, 1, 2\n2, 3, 4\n3, 5, 6\n*ELEMENT, TYPE=T3D2, ELSET=T\n4, 7, 8\n*ELSET, ELSET=ALL\nB, T\n*NSET, NSET=TIP\n2, 4, 6, 8\n*NSET, NSET=ALLN, GENERATE\n1, 8\n'
    s+='*BEAM SECTION, ELSET=B, MATERIAL=J, SECTION=PIPE\n10., 2.\n0., 0., -1.\n*SOLID SECTION, ELSET=T, MATERIAL=J\n60.\n'+H
    s+='*INITIAL CONDITIONS, TYPE=TEMPERATURE\nALLN, 293.\n*AMPLITUDE, NAME=A\n0., 0., 4.E-5, 1., 1., 1.\n*BOUNDARY\n1, 1, 6\n3, 1, 6\n5, 1, 6\n7, 1, 3\n'
    s+='*STEP\n*DYNAMIC, EXPLICIT, ADIABATIC\n, 2.E-3\n*BOUNDARY, TYPE=VELOCITY, AMPLITUDE=A\n'+''.join('%d, %d, %d, %g\n'%(2*i,d+1,d+1,x/2e-3) for i,v in V.items() for d,x in enumerate(v+((0.,0.) if i==4 else ())))
    return s+'*OUTPUT, HISTORY, TIME INTERVAL=2.E-5\n*NODE OUTPUT, NSET=TIP\nRF, RM\n*ENERGY OUTPUT\nALLIE, ALLPD\n*OUTPUT, FIELD, NUMBER INTERVAL=1\n*ELEMENT OUTPUT, ELSET=ALL\nS, PEEQ, TEMP\n*END STEP\n'


def compare(root, what):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
    from crashproof.explicit.from_abaqus import model_from_abaqus, solver_from_abaqus
    m = model_from_abaqus(os.path.join(root, *{'rel': ('relxpl', 'relxpl.inp'), 'heat': ('heat', 'heat.inp')}[what]), strict=False)
    print('errors', m.abaqus.errors())
    s = solver_from_abaqus(m)
    if what == 'heat':
        s.run()
        for i, b in enumerate(m.blocks):
            for e in range(b.ne):
                print(type(b).__name__, 'F', b.F[e].cpu().numpy(), 'T', np.unique(b.temp[e].cpu().numpy().round(3)))
        return print('ALLIE %.5g' % s.E['ALLIE'], 'ALLPD %.5g' % s.E['ALLPD'], 'tip', np.c_[s.fint[1::2].cpu(), s.mint[1::2].cpu()].round(1))
    k, f, U, R, n = [8, 12, 16], [0, 24], 0., 0., 0
    while s.t < m.T * (1 - 1e-9):
        s.step()
        if s.t > 0.1:                            # mean over the residual vibration
            U, R, n = U + s.u[k].cpu().numpy(), R + np.c_[s.fint[f].cpu(), s.mint[f].cpu()], n + 1
    U, R = U / n, R / n
    print(U, R, sep='\n')
    print('displacements %.1e, forces %.1e, moments %.1e of the largest' % tuple(
        np.abs(a - b).max() / np.abs(b).max() for a, b in ((U, U_ABQ), (R[:, :3], R_ABQ[:, :3]), (R[:, 3:], R_ABQ[:, 3:]))))


if __name__ == '__main__':
    root = sys.argv[1]
    if len(sys.argv) > 2:
        compare(root, sys.argv[2])
    else:
        for n, t in (('relstd', frame('std')), ('relxpl', frame('xpl')), ('heat', heat())):
            os.makedirs(os.path.join(root, n), exist_ok=True)
            open(os.path.join(root, n, n + '.inp'), 'w').write(t)
