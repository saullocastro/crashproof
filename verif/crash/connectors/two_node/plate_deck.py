r"""Deck of a mass of 100 kg on a connector on a distributing coupling of a plate that falls on a rigid ground (mm, kg, s, mN)

    python plate_deck.py plate.inp
"""
import sys


def deck(n=12, T=0.03, dtout=1e-4, abaqus_out=True, order='1,2', k=2.e6, c=0., scale=1., ori=False, integ=''):
    L=400.; h=L/n; o=['*HEADING','mass on a connector on a plate, mm kg s','*NODE, NSET=NPL']
    nid=lambda i,j: 1+i+(n+1)*j
    o+=['%d, %.10g, %.10g, 0.'%(nid(i,j),i*h,j*h) for j in range(n+1) for i in range(n+1)]
    A,B=9001,9002
    o+=['*NODE, NSET=NREF','%d, 200., 200., 0.'%A,'*NODE, NSET=NSEAT','%d, 200., 200., 0.'%B]
    o+=['*NODE, NSET=NG']+['%d, %g, %g, -12.'%(9100+q,x,y) for q,(x,y) in enumerate(((-300,-300),(700,-300),(700,700),(-300,700)))]+['*NODE, NSET=NGR','9200, 200., 200., -12.']
    o+=['*ELEMENT, TYPE=S4R, ELSET=PLATE']+['%d, %d, %d, %d, %d'%(1+i+n*j,nid(i,j),nid(i+1,j),nid(i+1,j+1),nid(i,j+1)) for j in range(n) for i in range(n)]
    o+=['*ELEMENT, TYPE=R3D4, ELSET=GROUND','8001, 9100, 9101, 9102, 9103','*RIGID BODY, REF NODE=9200, ELSET=GROUND']
    o+=['*ELEMENT, TYPE=MASS, ELSET=SEAT','8100, %d'%B,'*MASS, ELSET=SEAT','%g'%(100.*scale)]
    o+=['*ELEMENT, TYPE=MASS, ELSET=MG','8101, 9200','*MASS, ELSET=MG','1.','*ELEMENT, TYPE=ROTARYI, ELSET=IG','8102, 9200','*ROTARY INERTIA, ELSET=IG','1e4, 1e4, 1e4']
    a,b=(A,B) if order=='1,2' else (B,A)
    o+=['*ELEMENT, TYPE=CONN3D2, ELSET=SPRING','8200, %d, %d'%(a,b),'*CONNECTOR SECTION, ELSET=SPRING, BEHAVIOR=SOFT','CARTESIAN,']+(['OB,'] if ori else [])
    o+=['*ORIENTATION, NAME=OB','0.6,0.8,0., -0.48,0.36,0.8'] if ori else []
    o+=['*CONNECTOR BEHAVIOR, NAME=SOFT'+integ]
    for i in (1,2,3): o+=['*CONNECTOR ELASTICITY, COMPONENT=%d'%i,'%g,'%k]+(['*CONNECTOR DAMPING, COMPONENT=%d'%i,'%g,'%c] if c else [])
    m=n//2; pat=[nid(i,j) for j in range(m-1,m+2) for i in range(m-1,m+2)]
    o+=['*NSET, NSET=NPAT']+['%d'%q for q in pat]+['*SURFACE, TYPE=NODE, NAME=PAT','NPAT, 1.','*COUPLING, CONSTRAINT NAME=CP, REF NODE=%d, SURFACE=PAT'%A,'*DISTRIBUTING']
    o+=['*MATERIAL, NAME=AL','*DENSITY','2.7e-6','*ELASTIC','7.e7, 0.33','*PLASTIC','3.e5, 0.','4.e5, 0.2','*SHELL SECTION, ELSET=PLATE, MATERIAL=AL','8., 5']
    o+=['*SURFACE INTERACTION, NAME=IC','*FRICTION','0.2']
    o+=['*BOUNDARY','9200, 1, 6','*INITIAL CONDITIONS, TYPE=VELOCITY','NPL, 3, -3000.','NREF, 3, -3000.','NSEAT, 3, -3000.','NSEAT, 1, 300.']
    o+=['*STEP, NLGEOM=YES','*DYNAMIC, EXPLICIT',', %g'%T,'*DLOAD',', GRAV, 9810., 0., 0., -1.','*CONTACT','*CONTACT INCLUSIONS, ALL EXTERIOR','*CONTACT PROPERTY ASSIGNMENT',',, IC']
    o+=['*OUTPUT, HISTORY, TIME INTERVAL=%g'%dtout,'*NODE OUTPUT, NSET=NSEAT','U, V, A','*OUTPUT, HISTORY, TIME INTERVAL=%g'%dtout,'*ENERGY OUTPUT','ALLKE, ALLIE, ALLSE, ALLPD, ALLVD, ALLWK, ETOTAL']
    if abaqus_out: o+=['*ELEMENT OUTPUT, ELSET=SPRING','CTF, CU','*NODE OUTPUT, NSET=NREF','U, V']
    return '\n'.join(o+['*END STEP'])+'\n'
if __name__=='__main__': open(sys.argv[1],'w').write(deck())
