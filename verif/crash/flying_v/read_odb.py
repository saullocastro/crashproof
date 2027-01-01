"""Histories of an .odb of the drop test in the form of curves.json of run_drop.py: ``abaqus python read_odb.py JOB.odb OUT.json``

Python 2.7 of Abaqus. Nodes by the name of each node set with this one node, energies by the element set, contact forces by the surface.
"""
from __future__ import print_function
import json
import sys

from odbAccess import openOdb

odb = openOdb(sys.argv[1], readOnly=True)
root = odb.rootAssembly
single = {}
for inst, sets in [("", root.nodeSets)] + [(i.name, i.nodeSets) for i in root.instances.values()]:
    for name in sets.keys():
        q = sets[name].nodes
        q = [n for part in q for n in (part if hasattr(part, "__len__") else [part])]
        if len(q) == 1:
            single.setdefault((q[0].instanceName or inst, q[0].label), set()).add(name.upper())
out = dict(deck=sys.argv[1].replace("\\", "/").split("/")[-1], nodes={}, energies={}, set_energies={}, contact={}, other=[])
for s in odb.steps.values():
    for r in s.historyRegions.values():
        for key in r.historyOutputs.keys():
            data = r.historyOutputs[key].data
            q = dict(time=[float("%.8g" % t) for t, _ in data], value=[float("%.8g" % v) for _, v in data])
            words = r.name.split()
            if words[0] == "Node":
                inst, label = words[1].rsplit(".", 1)
                names = single.get((inst, int(label)), ())
                for name in names:
                    out["nodes"].setdefault(name, {})[key] = q
                if names:
                    continue
            if key.startswith("CFT"):
                out["contact"].setdefault(key.split()[-1].split("/")[-1].upper(), {})[key.split()[0]] = q
            elif key.startswith("ALL") or key == "ETOTAL":
                key = key.split()[0]
                if words[0].upper() == "ASSEMBLY":
                    out["energies"][key] = q
                else:
                    out["set_energies"].setdefault(words[-1].split(".")[-1].upper(), {})[key] = q
            else:
                out["other"].append([r.name, key])
with open(sys.argv[2], "w") as f:
    json.dump(out, f, sort_keys=True)
print(sorted(out["nodes"])[:5], sorted(out["set_energies"]), sorted(out["contact"]), sorted(out["energies"]), out["other"][:5])
