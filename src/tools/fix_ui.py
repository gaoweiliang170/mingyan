# -*- coding: utf-8 -*-
import re

p = r'F:\mingyan\app\static\index.html'
s = open(p, 'r', encoding='utf-8').read()
print('len_before', len(s))

bad = "if (!; try { ev = JSON.parse(line.slice(5).trim()); } catch(e){ continue; }"
good = ("if (!)) continue;\n"
        "        let ev;\n"
        "        try { ev = JSON.parse(line.slice(5).trim()); } catch(e){ continue; }")
print('has_bad_block', bad in s)
s = s.replace(bad, good)

before = re.findall(r"\u786e\u8ba4\u8bf7\u6c42\u53d1.{0,4}\u5931\u8d25", s)
print('found_garbled', before)
s = re.sub(r"\u786e\u8ba4\u8bf7\u6c42\u53d1.{0,4}\u5931\u8d25", "\u786e\u8ba4\u8bf7\u6c42\u53d1\u9001\u5931\u8d25", s)

open(p, 'w', encoding='utf-8').write(s)

s2 = open(p, 'r', encoding='utf-8').read()
print('len_after', len(s2))
print('still_bad_block', bad in s2)
print('has_data_guard', "line.st in s2)
print('has_let_ev', 'let ev;' in s2)
print('ok')