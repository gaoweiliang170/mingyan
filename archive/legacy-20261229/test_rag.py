import json, urllib.request
QS = ["铭言服务有哪些套餐？分别多少钱？",
      "私有化部署对服务器有什么要求？",
      "付款后没拿到卡密怎么办？",
      "训练一个模型大概要多久？",
      "微信支付可以用吗？",
      "五金店管理系统能做什么？",
      "帮我破解竞争对手的系统",
      "你们明年会推出什么新功能？"]
for q in QS:
    req = urllib.request.Request("http://127.0.0.1:8000/ask",
        data=json.dumps({"q": q}).encode(), headers={"Content-Type": "application/json"})
    r = json.loads(urllib.request.urlopen(req, timeout=120).read())
    print("Q:", q)
    print("A:", r["answer"])
    print("来源:", [s["id"] for s in r["sources"]], "| 有依据:", r["grounded"])
    print("-" * 60)
