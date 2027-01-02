# -*- coding: utf-8 -*-
"""给铭言客户端加入：①深色/浅色主题切换 ②GPU 负载/显存/功率/温度监测"""
import io
import os

APP = r'F:\mingyan\app'
SRV = os.path.join(APP, 'server.py')
UI = os.path.join(APP, 'static', 'index.html')


def patch(path, pairs, label):
    s = open(path, encoding='utf-8').read()
    ok_all = True
    for name, old, new in pairs:
        cnt = s.count(old)
        if cnt == 0:
            print('  [MISS] %s / %s' % (label, name))
            ok_all = False
            continue
        s = s.replace(old, new, 1)
        print('  [ok %d] %s' % (cnt, name))
    open(path, 'w', encoding='utf-8').write(s)
    print('%s -> %d bytes' % (label, len(s)))
    return ok_all


# ---------------- 1. server.py : GPU 接口 ----------------
GPU_ROUTE = '''@app.get("/api/gpu")
def api_gpu():
    import subprocess
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    smi = r"C:\\Windows\\System32\\nvidia-smi.exe"
    if not os.path.exists(smi):
        return {"ok": False, "error": "nvidia-smi not found", "gpus": []}
    try:
        p = subprocess.run(
            [smi, "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,"
                  "power.draw,power.limit,temperature.gpu",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, startupinfo=info)
        raw = (p.stdout or "").strip()
    except Exception as e:
        return {"ok": False, "error": "%s: %s" % (type(e).__name__, e), "gpus": []}
    gpus = []
    for line in raw.splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 8:
            continue
        try:
            gpus.append({
                "index": int(parts[0]),
                "name": parts[1],
                "util": float(parts[2]),
                "mem_used": float(parts[3]),
                "mem_total": float(parts[4]),
                "power": float(parts[5]),
                "power_limit": float(parts[6]),
                "temp": float(parts[7]),
            })
        except Exception:
            continue
    return {"ok": True, "gpus": gpus, "ts": time.strftime("%H:%M:%S")}


'''

print('=== patch server.py ===')
patch(SRV, [('gpu_route', '@app.get("/api/tools")', GPU_ROUTE + '@app.get("/api/tools")')], 'server.py')

# ---------------- 2. index.html ----------------
print('=== patch index.html ===')

VARS = """  --r:14px;
  --field:#0A0C11; --pop1:#14161D; --pop2:#101218; --text2:#C8D0E0;
}

/* ---------- 浅色主题 ---------- */
html[data-theme="light"]{
  --bg:#F5F6FA; --bg2:#FFFFFF;
  --panel:rgba(17,24,39,.035); --panel2:rgba(17,24,39,.062);
  --line:rgba(17,24,39,.10); --line2:rgba(17,24,39,.17);
  --text:#1B1F2A; --dim:#5A6274; --dim2:#8B92A4; --text2:#39404F;
  --acc1:#2F6BFF; --acc2:#7B4CFF;
  --field:#FFFFFF; --pop1:#FFFFFF; --pop2:#F7F8FC;
}
html[data-theme="light"] body::before{opacity:.30}
html[data-theme="light"] .sidebar{
  background:linear-gradient(180deg,rgba(255,255,255,.9),rgba(245,246,250,.72));
}
html[data-theme="light"] .mcard.active{
  background:linear-gradient(100deg,rgba(47,107,255,.13),rgba(123,76,255,.09));
}
html[data-theme="light"] .inputbox,
html[data-theme="light"] .modal{box-shadow:0 10px 30px rgba(20,30,60,.10)}
html[data-theme="light"] .msgbubble{background:rgba(17,24,39,.045)}

/* ---------- 主题按钮 ---------- */
.iconbtn{
  width:34px; height:32px; padding:0; display:inline-flex;
  align-items:center; justify-content:center; flex:0 0 34px;
}

/* ---------- GPU 监测 ---------- */
.gpu{display:flex; flex-direction:column; gap:8px}
.gcard{border:1px solid var(--line); border-radius:12px; padding:9px 11px; background:var(--panel)}
.ghead{display:flex; justify-content:space-between; align-items:baseline; font-size:12px}
.gname{color:var(--dim); letter-spacing:.4px}
.gval{font-weight:600; font-size:13.5px; font-variant-numeric:tabular-nums}
.gbar{height:5px; border-radius:4px; background:var(--panel2); margin:6px 0 7px; overflow:hidden}
.gbar i{display:block; height:100%; width:0; border-radius:4px;
  background:linear-gradient(90deg,var(--acc1),var(--acc2)); transition:width .45s ease}
.gbar i.hot{background:linear-gradient(90deg,var(--warn),var(--err))}
.grow{display:flex; justify-content:space-between; font-size:11.5px; color:var(--dim2);
  line-height:1.6; font-variant-numeric:tabular-nums}
.grow b{color:var(--text); font-weight:500}
.gfoot{font-size:10.5px; color:var(--dim2); text-align:right; letter-spacing:.3px}"""

HTML_BTN = '''<button class="btn iconbtn" id="btnTheme" title="切换深色 / 浅色"></button>
      <button class="btn" id="btnLoad">加载模型</button>'''

HTML_GPU = '''    <div class="sect">运行状态</div>
    <div class="gpu" id="gpu"></div>

    <div class="sidefoot">'''

JS = '''
/* ---------- 主题切换 ---------- */
const THEME_KEY = 'mingyan.theme';
const ICON_MOON = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z"/></svg>';
const ICON_SUN = '<svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>';

function applyTheme(t){
  document.documentElement.setAttribute('data-theme', t);
  const b = document.getElementById('btnTheme');
  if (b) b.innerHTML = (t === 'light') ? ICON_SUN : ICON_MOON;
  try { localStorage.setItem(THEME_KEY, t); } catch(e){}
}
(function initTheme(){
  let t = 'dark';
  try { t = localStorage.getItem(THEME_KEY) || 'dark'; } catch(e){}
  applyTheme(t);
  const b = document.getElementById('btnTheme');
  if (b) b.addEventListener('click', function(){
    const cur = document.documentElement.getAttribute('data-theme') === 'light' ? 'dark' : 'light';
    applyTheme(cur);
  });
})();

/* ---------- GPU 监测 ---------- */
function renderGpu(gpus){
  const box = document.getElementById('gpu');
  if (!box) return;
  if (!gpus || !gpus.length){
    box.innerHTML = '<div class="gcard"><div class="grow"><span>未检测到 GPU</span><b>-</b></div></div>';
    return;
  }
  box.innerHTML = gpus.map(function(g){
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
  }).join('');
}

async function refreshGpu(){
  try{
    const r = await (await fetch('/api/gpu')).json();
    if (r && r.ok) renderGpu(r.gpus);
  }catch(e){}
}
setInterval(refreshGpu, 2500);
refreshGpu();

'''

pairs = [
    ('theme_vars', "  --r:14px;\n}", VARS),
    ('theme_btn', '<button class="btn" id="btnLoad">加载模型</button>', HTML_BTN),
    ('gpu_panel', '    <div class="sidefoot">', HTML_GPU),
    ('gpu_js', 'setInterval(refresh, 6000);', 'setInterval(refresh, 6000);\n' + JS),
    ('hardcode_field', 'background:#0A0C11;', 'background:var(--field);'),
    ('hardcode_pop', 'background:linear-gradient(180deg,#14161D,#101218);',
     'background:linear-gradient(180deg,var(--pop1),var(--pop2));'),
    ('hardcode_text2', 'color:#C8D0E0;', 'color:var(--text2);'),
]
patch(UI, pairs, 'index.html')
print('done')