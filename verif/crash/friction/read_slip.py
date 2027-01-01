"""Displacement, velocity, normal and shear contact force of all nodes in every frame: ``abaqus python read_slip.py JOB.odb OUT.npz`` (arrays t, u, v, n, s)"""
from __future__ import print_function
import sys

import numpy as np
from odbAccess import openOdb

odb = openOdb(sys.argv[1], readOnly=True)
step = list(odb.steps.values())[-1]
n = max(v.label for i in odb.rootAssembly.instances.values() for v in i.nodes)
T, R = [], dict(U=[], V=[], CNORMF=[], CSHEARF=[])
for fr in step.frames:
    T.append(fr.frameValue)
    for k in R:
        x = np.zeros((n, 3))
        for name in fr.fieldOutputs.keys():
            if name.split(' ')[0] == k:
                for b in fr.fieldOutputs[name].bulkDataBlocks:
                    try:
                        d = np.array(b.dataDouble)
                    except Exception:
                        d = np.array(b.data)
                    x[np.array(b.nodeLabels) - 1] += d.reshape(len(b.nodeLabels), -1)[:, :3]
        R[k].append(x)
np.savez(sys.argv[2], t=np.array(T), u=np.array(R['U']), v=np.array(R['V']), n=np.array(R['CNORMF']), s=np.array(R['CSHEARF']))
print(len(T), 'frames', n, 'nodes')
