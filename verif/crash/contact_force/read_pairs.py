"""Displacement, acceleration and contact force of all nodes in every frame of an .odb: ``abaqus python read_pairs.py JOB.odb OUT.npz``

Arrays ``t`` (frames), ``u``, ``a``, ``f`` (frames, nodes, 3), node ``i`` has the label ``i + 1``, and ``e``, the time increment of each element in the last frame. Python 2.7 of Abaqus."""
from __future__ import print_function
import sys

import numpy as np
from odbAccess import openOdb

odb = openOdb(sys.argv[1], readOnly=True)
step = list(odb.steps.values())[-1]
n = max(v.label for i in odb.rootAssembly.instances.values() for v in i.nodes)
e = np.zeros(max(v.label for i in odb.rootAssembly.instances.values() for v in i.elements))
for v in step.frames[-1].fieldOutputs['EDT'].values if 'EDT' in step.frames[-1].fieldOutputs.keys() else ():
    e[v.elementLabel - 1] = v.data
T, R = [], dict(U=[], A=[], C=[])
for fr in step.frames:
    T.append(fr.frameValue)
    for k in R:
        x = np.zeros((n, 3))
        for name in fr.fieldOutputs.keys():
            if name == k or (k == 'C' and name.startswith('CNORMF')):
                for b in fr.fieldOutputs[name].bulkDataBlocks:
                    lab = np.array(b.nodeLabels) - 1
                    try:
                        d = np.array(b.dataDouble)
                    except Exception:
                        d = np.array(b.data)
                    x[lab] += d.reshape(len(lab), -1)[:, :3]
        R[k].append(x)
np.savez(sys.argv[2], t=np.array(T), u=np.array(R['U']), a=np.array(R['A']), f=np.array(R['C']), e=e)
print(len(T), 'frames', n, 'nodes')
