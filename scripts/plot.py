import matplotlib.pyplot as plt
import json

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
print(len([i for i in data if i["l"] != "Gemini 3 Flash low"]))
with open("benchmark/results.json", "w") as f:
    json.dump(d, f)