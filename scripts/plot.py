import matplotlib.pyplot as plt
import json

import numpy as np

# with open("knowledge_base/save.json", "r") as f:
#     data = json.load(f)
#     tmp = list(filter(lambda x: x["l"] == "Gemini 3 Flash minimal", data))
#     print(sum([i["c"] for i in tmp])/len(tmp))

# # x = [i["c"] for i in data]
# # y = [i["P"] for i in data]

# # plt.scatter(x, y)
# # # plt.plot(x, y)
# # plt.show()


# # print(len([i for i in data if i["l"] != "Gemini 3 Flash low"]))
# # print(sum([i["c"] for i in data])/len(data))
# p_set = set([0,0.25,0.5,0.75,1])
# x = []
# y = []
# for p in p_set:
#     with open(f"benchmark/results_p-{p}.json", "r") as f:
#         data = json.load(f)
#     print(p, data["num_correct"], data["total_cost"], data["correct"], data["models"].count("Gemini 3 Flash low"), data["models"].count("Gemini 3 Flash minimal"))
#     x.append(1-p)
#     y.append(data["num_correct"]/30)

# plt.scatter(x, y)
# plt.show()

# y = np.linspace(0, 0, 30, dtype=int)
# for p in p_set: 
#     with open(f"benchmark/results_p-{p}.json", "r") as f:
#         data = json.load(f)
#         y += data["correct"]
    
# plt.scatter(np.linspace(0, 29, 30, dtype=int), y)
# plt.show()

# x = np.linspace(0, 29, 30, dtype=int)
# y = data["cost"]
# plt.scatter(x, y)
# plt.show()


# print(data["models"].count("Gemini 3 Flash low"))
# print(data["models"].count("Gemini 3 Flash minimal"))
# print(data["fail"])
# print(data["total_cost"])
# print(sum(data["cost"])/210)

# w_set = set([0.25, 0.5, 0.75, 1])
# for w_c in w_set:
#     with open(f"benchmark/results_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         print(w_c, data["num_correct"], data["total_cost"], data["correct"], data["models"].count("Gemini 3 Flash low"), data["models"].count("Gemini 3 Flash minimal"))


# with open("knowledge_base/genetics.json", "r") as f:
#     data = json.load(f)
#     for i in range(8):
#         filtered_list = list(filter(lambda x: sum(x["g"]) == i, data))
#         # print(filtered_list)
#         if filtered_list:
#             print(sum([o["P"] for o in filtered_list]) / len(filtered_list))
#         else:
#             print("No entries with g =", i)

from datasets import load_dataset

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("lime-nlp/MATH_Difficulty", "Difficulty Score")
print(ds['train'])