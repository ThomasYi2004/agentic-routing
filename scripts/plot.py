import matplotlib.pyplot as plt
import json

import numpy as np

with open("knowledge_base/save.json", "r") as f:
    data = json.load(f)

x = [i["c"] for i in data]
y = [i["P"] for i in data]

plt.scatter(x, y)
# plt.plot(x, y)
plt.show()


d = dict()
d[1] = 2
d[2] = 3
d[3] = [1,2]
# print(len([i for i in data if i["l"] != "Gemini 3 Flash low"]))
# print(sum([i["c"] for i in data])/len(data))
p = 0.5
with open(f"benchmark/results_p-{p}.json", "r") as f:
    data = json.load(f)

x = np.linspace(0, 29, 30, dtype=int)
y = data["cost"]
plt.scatter(x, y)
plt.show()


print(data["models"].count("Gemini 3 Flash low"))
print(data["models"].count("Gemini 3 Flash minimal"))
print(data["fail"])
print(data["total_cost"])