"""Penalty contact between stacked shell layers coupled to a cohesive interface
(:class:`~crashproof.explicit.cohesive_contact.CohesiveContact` ``contacts``, Type7).

Units kg, mm, ms (kN, GPa, J). Two plates of Shell4 at the contact distance, the lower one
clamped at its edges, bonded by the interface; a Type7 contact of the upper nodes on the lower
segments with the gap of the shells, coupled to the interface:

- before any release the coupled contact changes nothing (bitwise equal to cohesive only);
- pairs released inside the contact gap: no force and no energy from the contact at release
  (release offset); without it the contact pushes the layers apart;
- impact of the upper plate, pairs released in shear under compression: energy balance with
  the contact energy and contact work = stored elastic energy.
"""
import math
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from crashproof.explicit.cohesive import BilinearTractionSeparation  # noqa: E402
from crashproof.explicit.cohesive_contact import CohesiveContact  # noqa: E402
from crashproof.explicit.contact import Surface, Type7  # noqa: E402
from crashproof.explicit.model import CrashModel, Prescribed  # noqa: E402
from crashproof.explicit.plane_stress import ElasticPlaneStress  # noqa: E402
from crashproof.explicit.shell4 import Shell4  # noqa: E402
from crashproof.explicit.solver import CrashSolver  # noqa: E402

T = 0.5


def stack(n=8, L=8., contact=True, law=None, g0=T, gap=T, v=(0., 0., 0.), offset=True, centre=2., auto=False):
    xs = np.linspace(0, L, n + 1)
    P = np.array([[x, y, 0.] for y in xs for x in xs])
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, g0]])
    mat = ElasticPlaneStress(70., 0.3, 2.7e-6)
    law = law or BilinearTractionSeparation(EN=1e3, ES=1e3, TN=1e3, TS=1e3, GIC=1e3, GIIC=1e3)
    ct = Type7(np.arange(npl, 2 * npl), Surface(conn, thick=T, kseg=35.), igap=1000, gap_min=gap,
               vis_s=0.)
    ct.release_offset = offset
    if auto:      # the automatic layer contact (E 70 of the shells: kseg 35, gap T)
        contact, ct = False, None
    cc = CohesiveContact(conn + npl, conn, law, t_main=T, t_sec=T, contacts=[ct] if contact else [],
                         layer_contact='auto' if (contact or auto) else False)
    edge = np.where((P[:, 0] < 1e-9) | (P[:, 0] > L - 1e-9) | (P[:, 1] < 1e-9) | (P[:, 1] > L - 1e-9))[0]
    v0 = np.zeros((len(X), 3))
    near = np.hypot(P[:, 0] - L / 2, P[:, 1] - L / 2) < centre
    v0[npl + np.where(near)[0]] = v
    model = CrashModel(X, rot=np.ones(len(X), bool), blocks=[Shell4(conn, T, mat), Shell4(conn + npl, T, mat), cc],
                       contacts=[ct] if contact else [], prescribed=[Prescribed(edge, (0, 1, 2, 3, 4, 5))],
                       v0=v0, T=1e3)
    if auto:
        ct = cc.auto_contact
        ct.release_offset = offset
    return CrashSolver(model), cc, ct


def balance(s):
    E = s.E
    return E['ALLWK'] + s.ke0 - E['ALLIE'] - E['ALLKE'] - E['ALLCT']


def _release_all(cc):
    cc.active[:] = False
    cc._update_bond()


def test_bonded_contact_changes_nothing():
    """While every pair is bonded the coupled contact gives no force: the histories equal those
    of the interface alone bit for bit (upper plate pushed down and sideways in its centre)"""
    H = {}
    for contact in (False, True):
        s, cc, ct = stack(contact=contact, v=(2., 0., -4.))
        h = []
        for _ in range(300):
            s.step()
            h += [s.u.clone(), s.fint.clone()]
        H[contact] = h
        if contact:
            assert float(s.fcont.abs().max()) == 0. and ct.energy == 0.
    assert all(torch.equal(a, b) for a, b in zip(H[False], H[True]))


@pytest.mark.parametrize('offset', [True, False])
def test_release_inside_gap(offset):
    """Layers bonded 0.05 inside the contact gap and released at rest, with and without offset

    The offset arms of a bent or sheared laminate can hold the layers so. With the release offset
    the contact starts without force and nothing moves; without it the contact pushes the layers
    apart, its work exceeds its stored energy by E_el(p) at release (energy created)"""
    s, cc, ct = stack(g0=T, gap=T + 0.05, offset=offset)
    for _ in range(5):
        s.step()
    _release_all(cc)
    for _ in range(400):
        s.step()
    ke = s.E['ALLKE']
    if offset:
        assert float(s.fcont.abs().max()) == 0. and ke == 0. and ct.energy == 0.
        assert ct.n_release_offset == len(cc.sec)
        assert math.isclose(ct.max_release_offset, 0.05, rel_tol=1e-9)
    else:
        k0, g, p = 0.5 * 35., T + 0.05, 0.05
        sg = (g - p) / g
        e_rel = k0 * g * g * (sg - 1. - math.log(sg))    # stored energy of one pair at release
        assert ke > 0.05 * e_rel
        assert ct.energy - ct.eelastic < -0.05 * e_rel


def _patch(contact, projection='closest', offset=True, auto=False):
    """Stack with a central patch of upper nodes pushed down and sideways at 1 mm/ms (the
    interface releases in shear under compression, the contact then carries the patch)"""
    s0, cc, ct = stack(contact=contact, offset=offset, auto=auto)
    m = s0.model
    npl = len(m.X0) // 2
    P = m.X0[:npl]
    patch = np.where(np.hypot(P[:, 0] - 4, P[:, 1] - 4) < 2.1)[0] + npl
    cc.material = BilinearTractionSeparation(EN=1e3, ES=1e3, TN=0.2, TS=0.02, GIC=2e-3, GIIC=2e-4)
    m.prescribed.append(Prescribed(patch, (0, 1, 2), kind='velocity', value=np.array([1., 0., -1.])))
    if contact or auto:
        ct.projection = projection
    return CrashSolver(m), cc, ct


def test_patch_release_energy():
    """Release in shear under compression, then contact of the released layers: energy balance

    Closest projection and release offset. The balance with the contact energy holds within 0.1 %
    of the external work, contact work = stored elastic energy within 2 %; the interface alone
    gives the same dissipation within 5 % (the contact acts on released pairs only).

    The pairs of the symmetric patch are released one by one, each release setting the thin plates
    vibrating, so round-off decides the order: from the first releases on a run depends on the last bits,
    which differ between CPU types (MKL takes other code paths; also with ``MKL_CBWR=COMPATIBLE``).
    Displacements changed by 1e-14 mm give the same scatter on one CPU: the balance of the interface
    alone is -1.2e-3 +- 0.8e-3 of the external work (24 runs, largest 2.9e-3), with contact at most 2e-4
    (8 runs) and work and stored energy differ by 0.5 to 0.9 %. The limits cover this."""
    res = {}
    for contact in (False, True):
        s, cc, ct = _patch(contact)
        for _ in range(2400):
            s.step()
        E = s.E
        assert not bool(cc.active.any())
        assert abs(E['ALLWK'] - E['ALLIE'] - E['ALLKE'] - E['ALLCT']) < (1e-3 if contact else 5e-3) * E['ALLWK']
        res[contact] = E['ALLDMD']
        if contact:
            assert E['ALLCT'] > 0.02 * E['ALLWK']
            assert abs(ct.energy - ct.eelastic) < 2e-2 * ct.eelastic
            assert ct.n_release_offset == len(cc.sec)
    assert math.isclose(res[True], res[False], rel_tol=5e-2)


def test_automatic_layer_contact_equals_explicit():
    """``layer_contact='auto'`` (default) builds the Type7 that the explicit tests give by hand
    (secondary nodes of the upper layer, main segments of the lower one, kseg = E t, gap
    (t_main + t_sec)/2, no damping, coupled): the patch release run is bitwise equal"""
    H = {}
    for auto in (False, True):
        s, cc, ct = _patch(not auto, auto=auto)
        assert len(s.model.contacts) == 1 and s.model.contacts[0] is ct and ct in cc.contacts
        if auto:
            assert ct is cc.auto_contact and float(ct.main_surf.kseg_np.max()) == 35.
        h = []
        for _ in range(1200):
            s.step()
            h += [s.u.clone(), s.fcont.clone()]
        H[auto] = (h, s.E['ALLCT'])
    assert H[True][1] != 0.
    assert all(torch.equal(a, b) for a, b in zip(H[False][0], H[True][0]))


def test_automatic_layer_contact_switches():
    """No automatic contact with ``layer_contact=False``, with contacts given, without the
    thicknesses, or when a side has no rotational degrees of freedom (not shells); one
    contact per interface however often the model is built"""
    law = BilinearTractionSeparation(EN=1e3, ES=1e3, TN=1., TS=1., GIC=1., GIIC=1.)
    n = 2
    xs = np.linspace(0, 2., n + 1)
    P = np.array([[x, y, 0.] for y in xs for x in xs])
    conn = np.array([[j * (n + 1) + i, j * (n + 1) + i + 1, (j + 1) * (n + 1) + i + 1,
                      (j + 1) * (n + 1) + i] for j in range(n) for i in range(n)])
    npl = len(P)
    X = np.vstack([P, P + [0, 0, T]])
    mat = ElasticPlaneStress(70., 0.3, 2.7e-6)
    blocks = lambda: [Shell4(conn, T, mat), Shell4(conn + npl, T, mat)]

    def model(rot=True, **kw):
        cc = CohesiveContact(conn + npl, conn, law, **kw)
        r = np.ones(len(X), bool) if rot else np.zeros(len(X), bool)
        return CrashModel(X, rot=r, blocks=blocks() + [cc]), cc

    m, cc = model(t_main=T, t_sec=T)
    assert len(m.contacts) == 1 and m.contacts[0] is cc.auto_contact
    assert np.array_equal(m.contacts[0].secondary_np, np.arange(npl, 2 * npl))
    m2 = CrashModel(X, rot=np.ones(len(X), bool), blocks=m.blocks, contacts=m.contacts)
    assert len(m2.contacts) == 1
    assert model(t_main=T, t_sec=T, layer_modulus=7.)[0].contacts[0].main_surf.kseg_np.max() == 3.5
    assert model(t_main=T, t_sec=T, layer_contact=False)[0].contacts == []
    assert model()[0].contacts == []
    assert model(rot=False, t_main=T, t_sec=T)[0].contacts == []
    ct = Type7(np.arange(npl, 2 * npl), Surface(conn, thick=T, kseg=35.), igap=1000, gap_min=T)
    m3, cc3 = model(t_main=T, t_sec=T, contacts=[ct])
    assert m3.contacts == [] and cc3.auto_contact is None
    with pytest.raises(ValueError):
        CohesiveContact(conn + npl, conn, law, layer_contact='on')
