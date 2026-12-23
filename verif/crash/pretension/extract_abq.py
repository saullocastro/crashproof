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
    # contact state (hand-over file version 2): per contact pair and secondary node COPEN
    # (gap, < 0 overclosure), CNORMF (force vector; magnitude -> force, direction -> normal),
    # CPRESS, CNAREA, CSHEARF (friction force vector -> force_t). Field names are 'COPEN    ASSEMBLY_S_WT/ASSEMBLY_S_AT' (one per pair)
    print('field outputs: %s' % sorted(fr.fieldOutputs.keys()))
    con = {}
    for key in fr.fieldOutputs.keys():
        var = key.split()[0]
        if var not in ('COPEN', 'CPRESS', 'CNORMF', 'CNAREA', 'CSHEARF'):
            continue
        pair = key[len(var):].strip()
        for v in fr.fieldOutputs[key].values:
            con.setdefault(pair, {}).setdefault(var, {})[v.nodeLabel] = np.array(v.data, float)
    for pair, dd in sorted(con.items()):
        if '/' in pair:
            sec, main = [p.split('_', 1)[1] if p.upper().startswith('ASSEMBLY_') else p
                         for p in pair.split('/')]
        else:
            sec, main = pair or 'general', ''
        g = 'contact/%s-%s/' % (sec, main) if main else 'contact/%s/' % sec
        # nodes without a contact partner have COPEN = -3.4e38 (no value): left out
        lab = np.array(sorted(k for k in dd['COPEN'] if abs(float(dd['COPEN'][k])) < 1e30), np.int64)
        res[g + 'node_id'] = lab
        res[g + 'gap'] = np.array([float(dd['COPEN'][k]) for k in lab])
        if 'CNORMF' in dd:
            f = np.array([np.ravel(dd['CNORMF'].get(k, np.zeros(3)))[:3] for k in lab])
            fn = np.sqrt((f ** 2).sum(1))
            res[g + 'force'] = fn
            nrm = f / np.maximum(fn, 1e-300)[:, None]
            res[g + 'normal'] = nrm
        if 'CSHEARF' in dd:
            res[g + 'force_t'] = np.array([np.ravel(dd['CSHEARF'].get(k, np.zeros(3)))[:3] for k in lab])
        if 'CPRESS' in dd:
            res[g + 'pressure'] = np.array([float(dd['CPRESS'].get(k, 0.)) for k in lab])
        if 'CNAREA' in dd:
            res[g + 'area'] = np.array([float(dd['CNAREA'].get(k, 0.)) for k in lab])
        res[g + 'attrs/secondary'] = np.array(sec)
        res[g + 'attrs/main'] = np.array(main)
        res[g + 'attrs/formulation'] = np.array('Abaqus/Standard surface-to-surface')
        print('contact %s: %d nodes, %d with COPEN < 0, sum CNORMF %s' % (
            pair, len(lab), int((res[g + 'gap'] < 0).sum()),
            res.get(g + 'force', np.zeros(1)).sum()))
    res['attrs/version'] = np.array(2 if con else 1)
    np.savez(job + '_state.npz', **res)
odb.close()
