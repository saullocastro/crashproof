r"""Composite version of a crash-tube OpenRadioss deck: the tube parts become layered COMPSH shells.

Reads a starter deck whose tube parts use ``/PROP/SHELL`` and one ``/MAT/PLAS_JOHNS`` (the
crash-tube decks of ``verif/crash/fused/check_tube.py``, units g, mm, ms) and writes a copy in
which

* the material of the parts listed in ``--parts`` (default 1, 2) is a ``/MAT/COMPSH``
  (``Iflag = 0``, Tsai-Wu plasticity, tensile damage, ``Ioff``) of a carbon/epoxy-like ply
  (E11 = 120 GPa, E22 = 8 GPa, MPa and g/mm^3), the other parts keep the original material
  under a new id;
* their ``/PROP/SHELL`` becomes a ``/PROP/SH_COMP`` with the same ``Ishell``, thickness,
  hourglass coefficients and ``Ithick``, layers ``--layup`` (degrees, from the bottom) and the
  reference vector along the tube axis (``--ref``).

The engine deck is used unchanged. Only cards read by :mod:`crashproof.radioss` are written;
the deck is meant for :func:`crashproof.explicit.from_radioss.model_from_radioss` (it was not
run with OpenRadioss).

    python verif/crash/fused/make_composite_tube.py tube_crash_0000.rad out_0000.rad [--layup 0,45,-45,90,90,-45,45,0]
        [--strength 1]
"""
import argparse
import re


def f20(x):
    return '%20s' % ('%.10g' % x)


def i10(n):
    return '%10d' % n


PLY = dict(rho=1.55e-3, E11=120000., E22=8000., NU12=0.3, G12=4500., G23=3000., G31=4500.,
           EPS_f1=0.025, EPS_f2=0.03, EPS_t1=0.012, EPS_m1=0.018, EPS_t2=0.006, EPS_m2=0.015, dmax=0.95,
           Wpmax=5., Wpref=1., Ioff=6, ratio=0.6, b=0.3, n=0.5, fmax=1.5,
           sig_1yt=1800., sig_2yt=60., sig_1yc=1200., sig_2yc=200., alpha=1., sig_12yc=80., sig_12yt=80.)


def compsh(mid, p):
    g = p.get
    s = '/MAT/COMPSH/%d\ncomposite_ply\n' % mid + f20(g('rho')) + '\n'
    s += f20(g('E11')) + f20(g('E22')) + f20(g('NU12')) + i10(0) + ' ' * 10 + f20(0.) + '\n'
    s += f20(g('G12')) + f20(g('G23')) + f20(g('G31')) + f20(g('EPS_f1')) + f20(g('EPS_f2')) + '\n'
    s += f20(g('EPS_t1')) + f20(g('EPS_m1')) + f20(g('EPS_t2')) + f20(g('EPS_m2')) + f20(g('dmax')) + '\n'
    s += f20(g('Wpmax')) + f20(g('Wpref')) + i10(int(g('Ioff'))) + ' ' * 10 + f20(g('ratio')) + '\n'
    s += f20(g('b')) + f20(g('n')) + f20(g('fmax')) + '\n'
    s += f20(g('sig_1yt')) + f20(g('sig_2yt')) + f20(g('sig_1yc')) + f20(g('sig_2yc')) + f20(g('alpha')) + '\n'
    s += f20(g('sig_12yc')) + f20(g('sig_12yt')) + f20(0.) + f20(0.) + i10(0) + '\n'
    s += f20(0.) * 3 + '\n' + i10(0) + f20(0.) + '\n'
    return s


def sh_comp(pid, title, ishell, hm, hf, hr, dn, thick, ithick, angles, ref):
    s = '/PROP/SH_COMP/%d\n%s\n' % (pid, title)
    s += i10(ishell) + i10(4) + i10(0) + i10(0) + ' ' * 20 + f20(0.) + '\n'
    # a negligible Dm (Dm = 0 selects a default membrane damping of OpenRadioss for law 25)
    s += f20(hm) + f20(hf) + f20(hr) + f20(1e-20) + f20(dn) + '\n'
    s += i10(len(angles)) + i10(0) + f20(thick) + f20(0.) + ' ' * 10 + i10(ithick) + i10(0) + '\n'
    s += f20(ref[0]) + f20(ref[1]) + f20(ref[2]) + i10(0) + ' ' * 10 + i10(0) + i10(0) + '\n'
    for k in range(0, len(angles), 5):
        s += ''.join(f20(a) for a in angles[k:k + 5]) + '\n'
    return s


def blocks(text):
    r"""Split a deck into (keyword line, body lines) blocks; comment lines kept in the bodies"""
    out, cur = [], None
    for line in text.splitlines(True):
        if line.startswith('/'):
            cur = [line, []]
            out.append(cur)
        elif cur is None:
            out.append(['', [line]])
        else:
            cur[1].append(line)
    return out


def data(lines):
    return [ln for ln in lines if not ln.startswith('#') and not ln.startswith('$')]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('starter')
    ap.add_argument('out')
    ap.add_argument('--parts', default='1,2')
    ap.add_argument('--layup', default='0,45,-45,90,90,-45,45,0')
    ap.add_argument('--ref', default='0,0,1')
    ap.add_argument('--strength', type=float, default=1., help='factor on the yield stresses, the damage and '
                    'failure strains and Wpmax (e.g. 0.1: a weak ply that damages and fails early)')
    a = ap.parse_args(argv)
    parts = {int(x) for x in a.parts.split(',')}
    angles = [float(x) for x in a.layup.split(',')]
    ref = [float(x) for x in a.ref.split(',')]
    B = blocks(open(a.starter).read())
    part_prop, part_mat = {}, {}
    for kw, body in B:
        m = re.match(r'/PART/(\d+)', kw)
        if m:
            d = data(body)
            pid, mid = int(d[1][0:10]), int(d[1][10:20])
            part_prop[int(m.group(1))] = pid
            part_mat[int(m.group(1))] = mid
    comp_props = {part_prop[p] for p in parts}
    mids = {part_mat[p] for p in part_mat}
    new_mid = max(mids) + 1          # COMPSH material id
    ply = dict(PLY)
    for k in ply:
        if k.startswith('sig_') or k.startswith('EPS_') or k == 'Wpmax':
            ply[k] = PLY[k] * a.strength
    out = []
    for kw, body in B:
        m = re.match(r'/PROP/SHELL/(\d+)', kw)
        if m and int(m.group(1)) in comp_props:
            d = data(body)
            c1, c2, c3 = d[1], d[2], d[3]
            ishell = int(c1[0:10])
            hm, hf, hr, dm, dn = (float(c2[i:i + 20].strip() or 0) for i in range(0, 100, 20))
            thick = float(c3[20:40])
            ithick = int(c3[70:80].strip() or 0)      # column of crashproof.radioss
            out.append(sh_comp(int(m.group(1)), d[0].strip(), ishell, hm, hf, hr, dn, thick, ithick, angles, ref))
            continue
        m = re.match(r'/PART/(\d+)', kw)
        if m and int(m.group(1)) in parts:
            d = data(body)
            line = d[1]
            line = line[:10] + i10(new_mid) + line[20:]
            out.append(kw + d[0] + line + ''.join(d[2:]))
            continue
        if kw.startswith('/MAT/') and new_mid is not None and int(kw.split('/')[-1]) == max(mids):
            out.append(kw + ''.join(body))
            out.append(compsh(new_mid, ply))
            continue
        out.append(kw + ''.join(body))
    open(a.out, 'w').write(''.join(out))
    print('wrote %s: parts %s -> /MAT/COMPSH/%d, props %s -> /PROP/SH_COMP %s'
          % (a.out, sorted(parts), new_mid, sorted(comp_props), angles))


if __name__ == '__main__':
    main()
