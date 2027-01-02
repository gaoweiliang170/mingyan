# -*- coding: utf-8 -*-
import io
import re

p = r'F:\mingyan\app\static\index.html'
s = io.open(p, encoding='utf-8').read()
lines = s.split('\n')
out = []
for i, l in enumerate(lines, 1):
    if re.search(r'\.topbar|\.foot|\.composer|\.inputwrap|\.chatwrap|\.inputbox|body\{|body::|\.main\{|rgba\(0,\s*0,\s*0', l):
        out.append('%d| %s' % (i, l[:170]))
io.open(r'F:\mingyan\tmp\scan.log', 'w', encoding='utf-8').write('\n'.join(out))