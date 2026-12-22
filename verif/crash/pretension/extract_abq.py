# abaqus python extract_abq.py <job>.odb  -> <job>_hist.csv (and <job>_state.npz for step 1 of lap_std)
import sys, numpy as np
from odbAccess import openOdb
from abaqusConstants import *
odb = openOdb(sys.argv[1], readOnly=True)
job = sys.argv[1][:-4]
rows = {}
for sname in odb.steps.keys():
    st = odb.steps[sname]
    for rname, reg in st.historyRegions.items():
        for oname, ho in reg.historyOutputs.items():
            d = np.array(ho.data)
            key = (rname.split('.')[-1] + '_' + oname)
            rows.setdefault(key, []).append(np.c_[d[:, 0] + st.totalTime, d[:, 1]])
out = open(job + '_hist.csv', 'w')
for k in sorted(rows):
    d = np.vstack(rows[k])
    for t, v in d:
        out.write('%s,%.10e,%.10e\n' % (k, t, v))
out.close()
# state after step 1 (Standard): crashproof state file in npz form (see crashproof.explicit.handover)
if 'Step-1' in odb.steps.keys() and job.endswith('std'):
    fr = odb.steps['Step-1'].frames[-1]
    inst = odb.rootAssembly.instances.values()[0]
    U = fr.fieldOutputs['U']
    lab = np.array([v.nodeLabel for v in U.values], np.int64)
    u = np.array([v.data for v in U.values], float)
    UR = fr.fieldOutputs['UR']
    ur = np.array([v.data for v in UR.values], float)
    res = {'nodes/id': lab, 'nodes/u': u, 'nodes/rot': ur}
    # shells: S at section points 1..5 (bottom to top) in the shell local system
    S = fr.fieldOutputs['S']
    sh = {}
    for v in S.values:
        if v.sectionPoint is None:
            continue
        sp = int(v.sectionPoint.number)
        sh.setdefault(v.elementLabel, {})[sp] = np.array(v.data, float)
    eids = sorted(sh)
    npt = max(len(sh[e]) for e in eids)
    st6 = np.zeros((len(eids), npt, 3))
    for i, e in enumerate(eids):
        for sp in range(1, npt + 1):
            d = sh[e][sp]
            st6[i, sp - 1] = [d[0], d[1], d[3]]   # S11, S22, S12 (S33 = 0)
    res['elements/shell/id'] = np.array(eids, np.int64)
    res['elements/shell/stress_local'] = st6
    # shell local axes (default: projection of global 1 on the surface): from the element
    # geometry, written by crashproof from the coordinates
    SF = fr.fieldOutputs['SF']
    SM = fr.fieldOutputs['SM']
    be = {}
    for v in SF.values:
        if len(v.data) == 3:   # beams: SF1 axial, SF2, SF3 shear
            be.setdefault(v.elementLabel, [None, None])[0] = np.array(v.data, float)
    for v in SM.values:
        if len(v.data) == 3:
            be.setdefault(v.elementLabel, [None, None])[1] = np.array(v.data, float)
    bids = sorted(k for k in be if be[k][0] is not None)
    res['elements/beam/id'] = np.array(bids, np.int64)
    res['elements/beam/force_local'] = np.array([be[k][0] for k in bids])
    res['elements/beam/moment_local'] = np.array([be[k][1] for k in bids])
    # pretension node: U1 (adjustment) and TF1
    for rname, reg in odb.steps['Step-1'].historyRegions.items():
        if rname.endswith('9999'):
            res['pretension/bolt/delta'] = np.array([reg.historyOutputs['U1'].data[-1][1]])
            res['pretension/bolt/force'] = np.array([reg.historyOutputs['TF1'].data[-1][1]])
    np.savez(job + '_state.npz', **res)
odb.close()
