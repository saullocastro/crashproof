r"""Names of the tests that a run of the suite skipped because it had no GPU, one per line, from its junit files

    python list_tests.py RESULTS.xml ... > gpu_tests.txt
"""
import re
import sys
import xml.etree.ElementTree as ET

out = set()
for path in sys.argv[1:]:
    for t in ET.parse(path).getroot().iter('testcase'):
        s = t.find('skipped')
        if s is not None and re.search('cuda|gpu', s.get('message') or '', re.I):
            out.add('%s.py::%s' % (t.get('classname').replace('.', '/'), t.get('name')))
print('\n'.join(sorted(out)))
