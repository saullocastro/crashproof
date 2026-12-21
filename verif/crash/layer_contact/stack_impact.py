"""Exploration: two-layer plate hit by a sphere, cohesive interface with/without coupled Type7

    python stack_impact.py T every
"""
import sys, time; sys.path.insert(0,'tests')
import numpy as np, torch
torch.set_default_dtype(torch.float64)
from test_layer_contact import *
from crashproof.explicit.rwall_shapes import RigidWallSphere
def impact(contact, offset, projection, n=8, L=16., V=10., law=None):
    xs = np.linspace(0, L, n + 1)
    P = np.array([[x, y, 0.] for y in xs for x in xs])
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, T], [[L/2, L/2, T + 0.5*T + 3. + 0.01]]])
    wn = len(X)-1
    mat = ElasticPlaneStress(70., 0.3, 2.7e-6)
    law = law or BilinearTractionSeparation(EN=1e3, ES=1e3, TN=0.01, TS=0.015, GIC=0.05e-3, GIIC=0.1e-3, mixed='bk', eta=2.)
    ct = Type7(np.arange(npl, 2 * npl), Surface(conn, thick=T, kseg=35.), igap=1000, gap_min=T, vis_s=0., projection=projection)
    ct.release_offset = offset
    cc = CohesiveContact(conn + npl, conn, law, t_main=T, t_sec=T, contacts=[ct] if contact else [],
                         layer_contact='auto' if contact else False)
    edge = np.where((P[:, 0] < 1e-9) | (P[:, 0] > L - 1e-9) | (P[:, 1] < 1e-9) | (P[:, 1] > L - 1e-9))[0]
    wall = RigidWallSphere(6., M=X[wn], nodes=np.arange(npl, 2*npl), node=wn, mass=2e-3, v0=(0., 0., -V))
    rot = np.ones(len(X), bool); rot[wn] = False
    model = CrashModel(X, rot=rot, blocks=[Shell4(conn, T, mat), Shell4(conn + npl, T, mat), cc], walls=[wall],
                       contacts=[ct] if contact else [], prescribed=[Prescribed(np.concatenate([edge, edge+npl]), (0, 1, 2, 3, 4, 5)), Prescribed(np.array([wn]), (0, 1))], T=1e3)
    return CrashSolver(model), cc, ct, wn
strong = BilinearTractionSeparation(EN=1e3, ES=1e3, TN=1e3, TS=1e3, GIC=1e3, GIIC=1e3)
for cfg in [(False,True,'closest','strong'),(False,True,'closest'),(True,False,'radioss'),(True,True,'radioss'),(True,False,'closest'),(True,True,'closest')]:
    s, cc, ct, wn = impact(*cfg[:3], law=strong if len(cfg)>3 else None)
    ke0 = s.E['ALLKE']; t0=time.time()
    k=0
    while s.t < float(sys.argv[1]):
        s.step(); k+=1
        if k % int(sys.argv[2]) == 0:
            E=s.E; b=ke0+E['ALLWK']-E['ALLIE']-E['ALLKE']-E['ALLCT']
            print(cfg, 'WK %.3e wall %.3e' % (E['ALLWK'], sum(float(w.work) for w in s.model.walls)), 't %.4f v %.2f rel %d DMD %.3e CT %.3e bal %.2e (%.2f%%) res %.2e pc %.2e' % (s.t, float(s.v[wn,2]), int((~cc.active).sum()), E['ALLDMD'], E['ALLCT'], b, 100*b/ke0, ct.energy-ct.eelastic if cfg[0] else 0, getattr(ct,'max_release_offset',0)), flush=True)
    print('time', time.time()-t0, k)
