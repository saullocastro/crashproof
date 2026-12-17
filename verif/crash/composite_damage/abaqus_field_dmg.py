# abaqus python field_dmg.py <job>.odb : per element centroid x, y and DAMAGEMT, DAMAGEMC, DAMAGESHR, LE11, LE12 (section point 1) at selected frames
import sys, os
from odbAccess import openOdb
odb = openOdb(sys.argv[1], readOnly=True)
base = os.path.splitext(sys.argv[1])[0]
st = odb.steps['load']
inst = odb.rootAssembly.instances.values()[0]
nod = dict((n.label, n.coordinates) for n in inst.nodes)
cen = {}
for e in inst.elements:
    xs = [nod[c] for c in e.connectivity]
    cen[e.label] = (sum(x[0] for x in xs) / 4., sum(x[1] for x in xs) / 4.)
f = open(base + '_field.csv', 'w')
f.write('frame,time,el,x,y,DAMAGEMT,DAMAGEMC,DAMAGESHR,LE11,LE22,LE12\n')
for fi, fr in enumerate(st.frames):
    vals = {}
    for v in ('DAMAGEMT', 'DAMAGEMC', 'DAMAGESHR'):
        for x in fr.fieldOutputs[v].values:
            vals.setdefault(x.elementLabel, {}).setdefault(v, x.data)
    for x in fr.fieldOutputs['LE'].values:
        d = vals.setdefault(x.elementLabel, {})
        if 'LE' not in d:
            d['LE'] = x.data
    for el in sorted(vals):
        d = vals[el]
        le = d.get('LE', (0, 0, 0, 0))
        f.write('%d,%.6e,%d,%.4f,%.4f,%.6f,%.6f,%.6f,%.6e,%.6e,%.6e\n' % (fi, fr.frameValue, el, cen[el][0], cen[el][1], d.get('DAMAGEMT', 0), d.get('DAMAGEMC', 0), d.get('DAMAGESHR', 0), le[0], le[1], le[3] if len(le) > 3 else 0))
f.close()
odb.close()
