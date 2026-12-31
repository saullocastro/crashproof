r"""Histories of an output database -> JSON; Python of Abaqus: abaqus python read_odb.py JOB"""
import json
import sys

from odbAccess import openOdb

odb, out = openOdb(sys.argv[1] + '.odb', readOnly=True), {}
for s in odb.steps.values():
    for r, h in s.historyRegions.items():
        for k, v in h.historyOutputs.items():
            out[r + '|' + k] = [list(map(float, p)) for p in v.data]
json.dump(out, open(sys.argv[1] + '.json', 'w'))
