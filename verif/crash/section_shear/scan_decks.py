r"""Layered shells of Radioss decks: blocks that get the warning of the set-up. Usage: python scan_decks.py deck_0000.rad ..."""
import sys
import warnings
warnings.simplefilter('ignore')
from crashproof.explicit.composite import LayeredSection
from crashproof.explicit.from_radioss import model_from_radioss
from crashproof.explicit.section_shear import SHEAR_WARN_RATIO, section_factor, stiffness_ratio
for p in sys.argv[1:]:
    try:
        m = model_from_radioss(p)
        m = m[0] if isinstance(m, tuple) else m
    except Exception as e:
        print('NOT READ', p.split('/')[-1], type(e).__name__, str(e)[:90].replace('\n', ' '))
        continue
    for i, b in enumerate(m.blocks):
        if isinstance(getattr(b, 'material', None), LayeredSection) and b.N > 1 and b.kshear > 0.:
            try:
                q = stiffness_ratio(b.material, b.kshear)
                print('WARNS' if q[1] > SHEAR_WARN_RATIO or q[0] < 1 / SHEAR_WARN_RATIO else 'ok', p.split('/')[-1], 'block', i, 'factor %.4g' % b.kshear, 'right %.4g' % section_factor(b.material)[0], q.round(3))
            except ValueError as e:
                print('no constants', p.split('/')[-1], i, e)
