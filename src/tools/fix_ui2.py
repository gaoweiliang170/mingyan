# -*- coding: utf-8 -*-
import re

p = r'F:\mingyan\app\static\index.html'
s = open(p, 'r', encoding='utf-8').read()
print('len_before', len(s))

bad = "if (!; try { ev = JSON.parse(line.slice(5).trim()); } catch(e){ continue; }"
good = "if (!)) continue;\n        let ev;\n        try { ev = JSON.parse(line.slice(5).trim()); } catch(e){ continue; }"
print('has_bad_block', bad in s)
s = s.replace(bad, good)

garbled = re.findall(r"确认请求发.{0,4}失败", s)
print('found_garbled', garbled)
s = re.sub(r"确认请求发.{0,4}失败", "确认请求发送失败", s)

open(p, 'w', encoding='utf-8').write(s)

s2 = open(p, 'r', encoding='utf-8').read()
print('len_after', len(s2))
print('still_bad_block', bad in s2)
print('has_guard', "line')" in s2)
print('ok')