import matplotlib.pyplot as plt
import json

with open("knowledge_base/save.json", "r") as f:
    data = json.load(f)

x = [i["c"] for i in data]
y = [i["P"] for i in data]

plt.scatter(x, y)
# plt.plot(x, y)
plt.show()
print(len([i for i in data if i["l"] == "Gemini 2 Flash Lite"]))