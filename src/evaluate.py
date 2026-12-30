import time
from chat import agent

cases = [
    ("Is order 57886 risky?", {"delay_risk"}),
    ("Why is order 66598 risky?", {"delay_risk", "order_facts"}),
    ("Next week's demand for Perfect Fitness Perfect Rip Deck?", {"demand_forecast"}),
    ("How much stock do we have for Perfect Fitness Perfect Rip Deck?", set()),
    ("Is order 999999999 risky?", {"delay_risk"}),
]

passed = 0
for i, (question, expected) in enumerate(cases):
    start = time.time()
    messages = agent.invoke({"messages": [("user", question)]},
                            {"configurable": {"thread_id": f"eval{i}"}})["messages"]
    used = {c["name"] for m in messages for c in getattr(m, "tool_calls", [])}
    ok = used == expected
    answer = messages[-1].content
    must = {0: "0.621", 1: "0.70", 2: "505.5"}.get(i)
    if must:
        ok = ok and must in answer
    if not ok:
        for m in messages:
            if m.type == "tool":
                print("  tool returned:", m.content)
    passed += ok
    print(f"\n{question}\n  tools: {used}  pass: {ok}  seconds: {time.time() - start:.1f}")
    print(" ", messages[-1].content)
    time.sleep(20)  # stay within free rate limits

print(f"\nTool choice: {passed}/{len(cases)}")