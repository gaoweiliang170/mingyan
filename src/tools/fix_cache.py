# -*- coding: utf-8 -*-
import io

p = r'F:\mingyan\app\server.py'
s = io.open(p, encoding='utf-8').read()
old = 'return FileResponse(os.path.join(HERE, "static", "index.html"))'
new = ('return FileResponse(os.path.join(HERE, "static", "index.html"),\n'
       '                        headers={"Cache-Control": "no-store, must-revalidate"})')
log = ['hit=%d' % s.count(old)]
s = s.replace(old, new, 1)
io.open(p, 'w', encoding='utf-8').write(s)

q = r'F:\mingyan\app\static\index.html'
t = io.open(q, encoding='utf-8').read()
i = t.find(':root{')
log.append('---- :root ----')
log.append(t[i:i + 420])
j = t.find('.scrollbody{')
log.append('---- scrollbody ----')
log.append(t[j:j + 240])
io.open(r'F:\mingyan\tmp\check.log', 'w', encoding='utf-8').write('\n'.join(log))