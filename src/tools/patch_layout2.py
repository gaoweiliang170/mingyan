# -*- coding: utf-8 -*-
import io

p = r'F:\mingyan\app\static\index.html'
s = io.open(p, encoding='utf-8').read()

pairs = [
    ('padding:20px 16px; border-right:1px solid var(--line);',
     'padding:20px 16px 0; border-right:1px solid var(--line); overflow:hidden;'),
    ('.models{display:flex; flex-direction:column; gap:8px}',
     '.models{display:flex; flex-direction:column; gap:8px}\n'
     '.scrollbody{flex:1 1 auto; min-height:0; overflow-y:auto; display:flex;\n'
     '  flex-direction:column; gap:14px; padding-right:3px; scrollbar-width:thin}\n'
     '.scrollbody::-webkit-scrollbar{width:6px}\n'
     '.scrollbody::-webkit-scrollbar-thumb{background:var(--line2); border-radius:4px}\n'
     '.scrollbody::-webkit-scrollbar-track{background:transparent}'),
    ('.sidefoot{margin-top:auto; display:flex; flex-direction:column; gap:8px}',
     '.sidefoot{margin-top:auto; display:flex; flex-direction:column; gap:8px; padding-bottom:20px}'),
    ('<div class="sect">模型档位</div>',
     '<div class="scrollbody">\n    <div class="sect">模型档位</div>'),
    ('<div class="sect">运行状态</div>',
     '</div>\n\n    <div class="sect">运行状态</div>'),
    ('.gcard{border:1px solid var(--line); border-radius:12px; padding:9px 11px; background:var(--panel)}',
     '.gcard{border:1px solid var(--line); border-radius:12px; padding:8px 10px; background:var(--panel)}'),
    ('.grow{display:flex; justify-content:space-between; font-size:11.5px; color:var(--dim2);\n'
     '  line-height:1.6; font-variant-numeric:tabular-nums}',
     '.grow{display:flex; justify-content:space-between; font-size:11px; color:var(--dim2);\n'
     '  line-height:1.5; font-variant-numeric:tabular-nums}'),
    ('.gpu{display:flex; flex-direction:column; gap:8px}',
     '.gpu{display:flex; flex-direction:column; gap:7px}'),
]

log = []
for i, (o, w) in enumerate(pairs):
    c = s.count(o)
    log.append('pair%d hit=%d' % (i, c))
    if c:
        s = s.replace(o, w, 1)

io.open(p, 'w', encoding='utf-8').write(s)
log.append('bytes=%d' % len(s))
io.open(r'F:\mingyan\tmp\pl.log', 'w', encoding='utf-8').write('\n'.join(log))