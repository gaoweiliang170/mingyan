# -*- coding: utf-8 -*-
import io
import re

p = r'F:\mingyan\app\static\index.html'
s = io.open(p, encoding='utf-8').read()
lines = s.split('\n')
out = []
for i, l in enumerate(lines, 1):
    if re.search(r'\.mcard|\.mtag|\.mtier|\.mbad|\.tag|\.mtitle|\.msize', l):
        out.append('%d| %s' % (i, l[:200]))
io.open(r'F:\mingyan\tmp\scan2.log', 'w', encoding='utf-8').write('\n'.join(out))