# -*- coding: utf-8 -*-
import io

p = r'F:\mingyan\app\static\index.html'
s = io.open(p, encoding='utf-8').read()

pairs = []

# 1) 新增 --bar / --fade 变量（深色）
pairs.append((
    '  --field:#0A0C11; --pop1:#14161D; --pop2:#101218; --text2:#C8D0E0;',
    '  --field:#0A0C11; --pop1:#14161D; --pop2:#101218; --text2:#C8D0E0;\n'
    '  --bar:rgba(10,11,15,.5); --fade:rgba(8,9,12,.9);'))

# 2) 浅色变量补充
pairs.append((
    '  --field:#FFFFFF; --pop1:#FFFFFF; --pop2:#F7F8FC;',
    '  --field:#FFFFFF; --pop1:#FFFFFF; --pop2:#F7F8FC;\n'
    '  --bar:rgba(255,255,255,.74); --fade:rgba(245,246,250,.93);'))

# 3) 顶部栏与输入区跟随主题
pairs.append((
    'border-bottom:1px solid var(--line); background:rgba(10,11,15,.5); backdrop-filter:blur(16px);',
    'border-bottom:1px solid var(--line); background:var(--bar); backdrop-filter:blur(16px);'))
pairs.append((
    '.composer{padding:12px 26px 18px; background:linear-gradient(180deg,transparent,rgba(8,9,12,.9) 42%)}',
    '.composer{padding:12px 26px 18px; background:linear-gradient(180deg,transparent,var(--fade) 42%)}'))

# 4) 浅色下的模型卡细节
pairs.append((
    'html[data-theme="light"] .msgbubble{background:rgba(17,24,39,.045)}',
    'html[data-theme="light"] .msgbubble{background:rgba(17,24,39,.045)}\n'
    'html[data-theme="light"] .mcard .tag{background:rgba(17,24,39,.07); border-color:var(--line2); color:var(--text)}\n'
    'html[data-theme="light"] .mcard.active .tag{color:#2F6BFF; border-color:rgba(47,107,255,.45); background:rgba(47,107,255,.12)}\n'
    'html[data-theme="light"] .mcard .bar{background:rgba(17,24,39,.09)}\n'
    'html[data-theme="light"] .chip,html[data-theme="light"] .btn{background:rgba(255,255,255,.9)}'))

# 5) GPU 卡片紧凑化 CSS
pairs.append((
    '.gcard{border:1px solid var(--line); border-radius:12px; padding:8px 10px; background:var(--panel)}',
    '.gcard{border:1px solid var(--line); border-radius:11px; padding:7px 10px 8px; background:var(--panel)}'))
pairs.append((
    '.gbar{height:5px; border-radius:4px; background:var(--panel2); margin:6px 0 7px; overflow:hidden}',
    '.gbar{height:4px; border-radius:4px; background:var(--panel2); margin:5px 0 5px; overflow:hidden}'))
pairs.append((
    '.grow{display:flex; justify-content:space-between; font-size:11px; color:var(--dim2);\n'
    '  line-height:1.5; font-variant-numeric:tabular-nums}',
    '.gsub{font-size:10.5px; color:var(--dim2); line-height:1.45;\n'
    '  font-variant-numeric:tabular-nums; letter-spacing:.2px}\n'
    '.grow{display:flex; justify-content:space-between; font-size:11px; color:var(--dim2);\n'
    '  line-height:1.5; font-variant-numeric:tabular-nums}'))

old_render = """  box.innerHTML = gpus.map(function(g){
    const util = Math.max(0, Math.min(100, g.util || 0));
    const hot = util >= 95 || (g.temp || 0) >= 80;
    return '<div class="gcard">' +
      '<div class="ghead"><span class="gname">GPU ' + g.index + '</span>' +
        '<span class="gval">' + util.toFixed(0) + '%</span></div>' +
      '<div class="gbar"><i class="' + (hot ? 'hot' : '') + '" style="width:' + util + '%"></i></div>' +
      '<div class="grow"><span>显存</span><b>' + (g.mem_used/1024).toFixed(1) + ' / ' + (g.mem_total/1024).toFixed(0) + ' GB</b></div>' +
      '<div class="grow"><span>功率</span><b>' + (g.power||0).toFixed(0) + ' / ' + (g.power_limit||0).toFixed(0) + ' W</b></div>' +
      '<div class="grow"><span>温度</span><b>' + (g.temp||0).toFixed(0) + ' °C</b></div>' +
      '</div>';
  }).join('');"""

new_render = """  box.innerHTML = gpus.map(function(g){
    const util = Math.max(0, Math.min(100, g.util || 0));
    const hot = util >= 95 || (g.temp || 0) >= 80;
    const mem = (g.mem_used/1024).toFixed(1) + '/' + (g.mem_total/1024).toFixed(0) + ' GB';
    const pw = (g.power||0).toFixed(0) + '/' + (g.power_limit||0).toFixed(0) + ' W';
    const tp = (g.temp||0).toFixed(0) + '°C';
    return '<div class="gcard">' +
      '<div class="ghead"><span class="gname">GPU ' + g.index + '</span>' +
        '<span class="gval">' + util.toFixed(0) + '%</span></div>' +
      '<div class="gbar"><i class="' + (hot ? 'hot' : '') + '" style="width:' + util + '%"></i></div>' +
      '<div class="gsub">显存 ' + mem + ' · 功率 ' + pw + ' · ' + tp + '</div>' +
      '</div>';
  }).join('');"""

pairs.append((old_render, new_render))

log = []
for i, (o, w) in enumerate(pairs):
    c = s.count(o)
    log.append('pair%d hit=%d' % (i, c))
    if c:
        s = s.replace(o, w, 1)

io.open(p, 'w', encoding='utf-8').write(s)
log.append('bytes=%d' % len(s))
io.open(r'F:\mingyan\tmp\patch3.log', 'w', encoding='utf-8').write('\n'.join(log))