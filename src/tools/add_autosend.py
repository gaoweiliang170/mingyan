# -*- coding: utf-8 -*-
p = r'F:\mingyan\app\static\index.html'
s = open(p, encoding='utf-8').read()

anchor = 'setInterval(refresh, 6000);'
snippet = '''setInterval(refresh, 6000);

/* ?q=... 自动发送，便于快速验证与分享演示 */
(function(){
  try{
    const q = new URLSearchParams(location.search).get('q');
    if (q) {
      setTimeout(function(){
        inputEl.value = q;
        inputEl.dispatchEvent(new Event('input'));
        send();
      }, 900);
    }
  }catch(e){}
})();'''

print('anchor_found', anchor in s)
s = s.replace(anchor, snippet)
open(p, 'w', encoding='utf-8').write(s)
print('written', len(s))