import re

import matplotlib.pyplot as plt
import json

from matplotlib.typing import ColorType
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from agent_route.agents.select_models import FeatureEntry
from sklearn.linear_model import LinearRegression, LogisticRegression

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
# x = []
# y = []
# w_set = set([0.25, 0.5, 0.75, 1,1.25])
# for w_c in w_set:
#     with open(f"benchmark/results_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         x.append(data["models"].count("Gemini 3 Flash low")/210)
#         y.append(data["num_correct"]/30)
#         print(w_c, data["models"].count("Gemini 3 Flash low"))
#         # print(w_c, data["num_correct"], data["total_cost"], data["correct"], data["models"].count("Gemini 3 Flash low"), data["models"].count("Gemini 3 Flash minimal"))

# plt.scatter(x, y)
# plt.show()
# with open("knowledge_base/genetics.json", "r") as f:
#     data = json.load(f)
#     for i in range(8):
#         filtered_list = list(filter(lambda x: sum(x["g"]) == i, data))
#         # print(filtered_list)
#         if filtered_list:
#             print(sum([o["P"] for o in filtered_list]) / len(filtered_list))
#         else:
#             print("No entries with g =", i)


# from datasets import load_dataset
# from sentence_transformers import SentenceTransformer

# # Login using e.g. `huggingface-cli login` to access this dataset
# ds = load_dataset("lime-nlp/MATH_Difficulty", "Difficulty Score")

# problems = np.array(ds['train']['problem'])
# difficulty_scores = (100-np.array(ds['train']['solved_percentage']))/100
# # print(difficulty_scores[0:3])
# A = np.empty((0, 384))
# embed_model = SentenceTransformer("all-MiniLM-L6-v2")
# ssize = len(problems)
# for problem in problems[0:ssize]:
#     prompt = problem
#     embedding = embed_model.encode(prompt, normalize_embeddings=True)
#     # features = [result['creativity_scope'][0], result['reasoning'][0], result['contextual_knowledge'][0], result['number_of_few_shots'][0], result['domain_knowledge'][0], result['constraint_ct'][0]]
#     A = np.vstack((A, embedding))
#     # print(result)
# print(np.linalg.matrix_rank(np.dot(A.T, A)))
# lamb = 1e-5
# x = np.linalg.solve(np.dot(A.T, A)+lamb*np.identity(384), np.dot(A.T, difficulty_scores[0:ssize]))
# print(x)
# json.dump(x.tolist(), open("knowledge_base/difficulty_weights.json", "w"))
# # print(np.dot(A,x))
# print(sum((np.dot(A,x)-difficulty_scores[0:ssize])**2)/ssize)

# with open("knowledge_base/genetics-3.json", "r") as f:
#     data = json.load(f)
#     print(len(data))
#     print("here",sum([sum(o["g"]) for o in data])/len(data))
#     print(sum([o["P"] for o in data])/len(data))



# w_c = 0.025
# w_q = 0
# x = []
# y = []
# w_set = [0.025,0.05]
# for w_c in w_set:
#     with open(f"benchmark/results_w_c-{w_c}_w_q-{w_q}.json", "r") as f:
#         data = json.load(f)
#         print(sum([sum(o["g"]) for o in data])/len(data))
#         print(sum([o["P"] for o in data])/len(data))
#         x.append(sum([sum(o["g"]) for o in data])/len(data))
#         y.append(sum([o["P"] for o in data])/len(data))
# plt.scatter(x, y)
# w_q = 1
# x = []
# y = []
# w_set = [0.01, 0.025, 0.05, 0.1,1]
# for w_c in w_set:
#     with open(f"benchmark/results_w_c-{w_c}_w_q-{w_q}.json", "r") as f:
#         data = json.load(f)
#         print(sum([sum(o["g"]) for o in data])/len(data))
#         print(sum([o["P"] for o in data])/len(data))
#         x.append(sum([sum(o["g"]) for o in data])/len(data))
#         y.append(sum([o["P"] for o in data])/len(data))
# plt.scatter(x, y)
# w_q = 2
# x = []
# y = []
# w_set = [0.01,0.025,0.026]
# for w_c in w_set:
#     with open(f"benchmark/results_w_c-{w_c}_w_q-{w_q}.json", "r") as f:
#         data = json.load(f)
#         print(sum([sum(o["g"]) for o in data])/len(data))
#         print(sum([o["P"] for o in data])/len(data))
#         x.append(sum([sum(o["g"]) for o in data])/len(data))
#         y.append(sum([o["P"] for o in data])/len(data))
    
# plt.scatter(x, y)
# plt.show()

# with open("benchmark/results_w_c-0.025_w_q-1.json", "r") as f:
#     data = json.load(f)
#     print(sum([sum(o["g"]) for o in data])/len(data))
#     print(sum([o["P"] for o in data])/len(data))

# with open("knowledge_base/genetics.json", "r") as f:
#     data = json.load(f)
#     print(len(data))

# x = []
# y = []
# with open("knowledge_base/save_features2.json", "r") as f:
#     data = json.load(f)
#     unrolled = [FeatureEntry(**o) for i in data for o in i]
#     print(sum([1 for o in unrolled if o.client == 1]))
#     P = sum([o[0]['P'] for o in data])/len(data)
#     cost = sum([o.cost for o in unrolled])/len(unrolled)
#     x.append(cost)
#     y.append(P)
#     print(cost,P)
#     print()

# p_set = [0.0,0.25,0.65,0.75, 1]
# for p in p_set:
#     with open(f"benchmark/random_p-{p}.json", "r") as f:
#         data = json.load(f)['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(cost,P)
#         print()

# plt.scatter(x,y)
# x = []
# y = []
# p_set = [0.001, 0.005, 0.01,0.025,0.05,0.075,0.1, 0.2]
# for p in p_set:
#     with open(f"benchmark/customselector2_w_c-{p}.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)
# # plt.show()

# with open(f"benchmark/evoroute_p-0.5.json", "r") as f:
#     data = json.load(f)
#     print(data['total_cost']/len(data['kb']))
#     print(sum([1 for o in data['kb'] if o['l'] != "Gemini 3 Flash low"]))
# x=[]
# y=[]
# w_set = [0.05,0.075,0.1,0.2]
# for w_c in w_set:
#     with open(f"benchmark/evoroute_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)['kb']
#         P = sum([o['P'] for o in data])/len(data)
#         cost = sum([o['c'] for o in data])/len(data)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)
# # plt.show()


# x=[]
# y=[]
# w_set = [0.01,0.025,0.05,0.075]
# for w_c in w_set:
#     with open(f"benchmark/customselector_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)

# x=[]
# y=[]
# w_set = [0.01,0.025,0.05,0.075,0.1]
# for w_c in w_set:
#     with open(f"benchmark/customselector_6dimfeatures_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)

# x=[]
# y=[]
# w_set = [0.005,0.01,0.025,0.05,0.075,0.1]
# for w_c in w_set:
#     with open(f"benchmark/customselector_7dimfeatures_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)

# x=[]
# y=[]
# w_set = [0.01,0.025,0.05,0.075]
# for w_c in w_set:
#     with open(f"benchmark/customselector_ancestorfeatures_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)

# x=[]
# y=[]
# w_set = [0.01,0.025,0.05,0.075,0.1,0.2]
# for w_c in w_set:
#     with open(f"benchmark/customselector_7dim_savefeatures3_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)

# x=[]
# y=[]
# w_set = [0.025,0.05,0.075]
# for w_c in w_set:
#     with open(f"benchmark/customselector_7dim_savefeatures4_w_c-{w_c}.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# plt.scatter(x,y)
# plt.show()


# x=[]
# y=[]
# n_set = [3,4,5]
# for n in n_set:
#     with open(f"benchmark/customselector_7dim_savefeatures{n}_w_c-0.05.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(cost)
#         y.append(P)
#         print(p, cost, P)
#         print()

# with open(f"benchmark/customselector_7dimfeatures_w_c-0.05.json", "r") as f:
#     data = json.load(f)
#     data = data['kb']
#     unrolled = [FeatureEntry(**o) for i in data for o in i]
#     P = sum([o[0]['P'] for o in data])/len(data)
#     cost = sum([o.cost for o in unrolled])/len(unrolled)
#     x.append(cost)
#     y.append(P)
#     print(p, cost, P)
#     print()

# plt.scatter(x,y)
# plt.show()


# x=[]
# y=[]
# n_set = [3,4,5]
# for n in n_set:
#     with open(f"benchmark/customselector_7dim_savefeatures{n}_w_c-0.05.json", "r") as f:
#         data = json.load(f)
#         data = data['kb']
#         unrolled = [FeatureEntry(**o) for i in data for o in i]
#         P = sum([o[0]['P'] for o in data])/len(data)
#         cost = sum([o.cost for o in unrolled])/len(unrolled)
#         x.append(n)
#         y.append(P)
#         print(p, cost, P)
#         print()

# with open(f"benchmark/customselector_7dimfeatures_w_c-0.05.json", "r") as f:
#     data = json.load(f)
#     data = data['kb']
#     unrolled = [FeatureEntry(**o) for i in data for o in i]
#     P = sum([o[0]['P'] for o in data])/len(data)
#     cost = sum([o.cost for o in unrolled])/len(unrolled)
#     x.append(2)
#     y.append(P)
#     print(p, cost, P)
#     print()

# plt.scatter(x,y)
# plt.show()

with open(f"knowledge_base/dmv_features_25.json", "r") as f:
    data = json.load(f)
    for i in range(1,10,2):
        print("Accuracy:", sum([o[i]['sigma'] for o in data])/len(data))

# classifier = RandomForestClassifier(n_estimators=1, random_state=42)
# X = [[1,2.5],[2,3],[2,4],[4,6]]
# y = [1,2,3,2]
# classifier.fit(X,y)
# y_pred = classifier.predict(X)
# print(y_pred)

# x=[]
# y=[]
# with open(f"knowledge_base/dmv_features_25.json", "r") as f:
#     data = json.load(f)
#     for suc in [0,1]:
#         for l in data:
#             for i in range(0,1,2):
#                 if (l[i+1]['sigma'] == suc):
#                     x.append(l[i]['cost'])
#                     y.append(l[i+1]['ratio'])
#         plt.scatter(x,y)
#         x=[]
#         y=[]
#     plt.show()

# x=[]
# y=[]
# with open(f"knowledge_base/dmv_features_25.json", "r") as f:
#     data = json.load(f)
#     for suc in [0,1]:
#         for l in data:
#             for i in range(2,3,2):
#                 if (l[i+1]['sigma'] == suc):
#                     x.append(l[i]['cost'])
#                     y.append(l[i+1]['ratio'])
#         if (suc == 1):
#             print(sum(y)/len(y))
#         plt.scatter(x,y)
#         x=[]
#         y=[]
#     plt.show()

# x=[]
# y=[]
# with open(f"knowledge_base/dmv_features_25.json", "r") as f:
#     data = json.load(f)
#     for suc in [0,1]:
#         for l in data:
#             for i in range(4,5,2):
#                 if (l[i+1]['sigma'] == suc):
#                     x.append(l[i]['cost'])
#                     y.append(l[i+1]['ratio'])
#         if (suc == 1):
#             print(sum(y)/len(y))
#         plt.scatter(x,y)
#         x=[]
#         y=[]
#     plt.show()

# x=[]
# y=[]
# with open(f"knowledge_base/dmv_features_25.json", "r") as f:
#     data = json.load(f)
#     for suc in [0,1]:
#         for l in data:
#             for i in range(6,7,2):
#                 if (l[i+1]['sigma'] == suc):
#                     x.append(l[i]['cost'])
#                     y.append(l[i+1]['ratio'])
#         if (suc == 1):
#             print(sum(y)/len(y))
#         plt.scatter(x,y)
#         x=[]
#         y=[]
#     plt.show()

# x=[]
# y=[]
# with open(f"knowledge_base/dmv_features_25.json", "r") as f:
#     data = json.load(f)
#     for suc in [0,1]:
#         for l in data:
#             for i in range(8,9,2):
#                 if (l[i+1]['sigma'] == suc):
#                     x.append(l[i]['cost'])
#                     y.append(l[i+1]['ratio'])
#         plt.scatter(x,y)
#         x=[]
#         y=[]
#     plt.show()

# P = []
# with open(f"knowledge_base/dmv_features_25.json", "r") as f:
#     data = json.load(f)
#     for i in range(0,9,2):
#         for l in data:
#             P.append(l[i+1]['sigma'])
#         print("Here:", sum(P)/len(P))

# for k in range(7):
#     x=[]
#     y=[]
#     with open(f"knowledge_base/save_features.json", "r") as f:
#         data = json.load(f)
#         for P in [0,1]:
#             for o in data:
#                 if (sum([1 for i in o if i['client'] == 1]) != k):
#                     continue
#                 tmp = 0
#                 for i in o:
#                     tmp += i['cost']
#                     if (i['id'] == 6 and i['P'] == P):
#                         y.append(i['percentage_agree'])
#                 if (len(y) == len(x)+1 and o[0]['P'] == P):
#                     x.append(tmp/len(o))
#             plt.scatter(x,y,label=P)
#             x=[]
#             y=[]
#     plt.legend()
#     plt.show()

w_c_set=[0,0.2,0.4,0.6,0.8,1]
x=[]
y=[]
for w_c in w_c_set:
    P = 0
    cost = 0
    for j in range(2,6):
        with open(f"benchmark/myselectordiff_random_r{j}-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P += sum([o[0]['P'] for o in data])/len(data)
            cost += sum([o.cost for o in unrolled])/len(unrolled)
    x.append(cost/4)
    y.append(P/4)
    print("difficulty",w_c,cost, P)
    print()

plt.scatter(x,y,label="random")

w_c_set=[0,0.5,0.6,0.7,0.8,0.9,0.92,0.94,0.96,0.98,1]
x=[]
y=[]
for w_c in w_c_set:
    P = 0
    cost = 0
    for j in range(2,6):
        with open(f"benchmark/myselectordiff_manual_r{j}-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P += sum([o[0]['P'] for o in data])/len(data)
            cost += sum([o.cost for o in unrolled])/len(unrolled)
    x.append(cost/4)
    y.append(P/4)
    print("difficulty",w_c,cost, P)
    print()

plt.scatter(x,y,label="difficulty")

w_c_set=[0,0.5,0.6,0.7,0.8,0.9,0.92,0.94,0.96,0.98,1]
x=[]
y=[]
for w_c in w_c_set:
    P = 0
    cost = 0
    for j in range(2,6):
        with open(f"benchmark/myselectordiff_manual_goodfilter_r{j}-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P += sum([o[0]['P'] for o in data])/len(data)
            cost += sum([o.cost for o in unrolled])/len(unrolled)
    x.append(cost/4)
    y.append(P/4)
    print("difficulty",w_c,cost, P)
    print()

plt.scatter(x,y,label="difficulty good filter")

w_c_set=[0,0.5,0.6,0.7,0.8,0.9,0.92,0.94,0.96,0.98,1]
x=[]
y=[]
for w_c in w_c_set:
    P = 0
    cost = 0
    for j in range(2,6):
        with open(f"benchmark/myselectordiff_manual_badfilter_r{j}-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P += sum([o[0]['P'] for o in data])/len(data)
            cost += sum([o.cost for o in unrolled])/len(unrolled)
    x.append(cost/4)
    y.append(P/4)
    print("difficulty",w_c,cost, P)
    print()

plt.scatter(x,y,label="difficulty bad filter")

w_c_set=[0,6,8,10,50,100,1000]
x=[]
y=[]
for w_c in w_c_set:
    P = 0
    cost = 0
    for j in range(2,6):
        with open(f"benchmark/myselectordiff_linreg_r{j}-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P += sum([o[0]['P'] for o in data])/len(data)
            cost += sum([o.cost for o in unrolled])/len(unrolled)
    x.append(cost/4)
    y.append(P/4)
    print("difficulty",w_c,cost, P)
    print()

plt.scatter(x,y,label="difficulty linreg")

# w_c_set=[0,10,20,30,40,50,100]
# x=[]
# y=[]
# for w_c in w_c_set:
#     P = 0
#     cost = 0
#     for j in range(2,6):
#         with open(f"benchmark/myselectordiff_gb_r{j}-{w_c}.json", "r") as f:
#             data = json.load(f)
#             data = data['kb']
#             unrolled = [FeatureEntry(**o) for i in data for o in i]
#             P += sum([o[0]['P'] for o in data])/len(data)
#             cost += sum([o.cost for o in unrolled])/len(unrolled)
#     x.append(cost/4)
#     y.append(P/4)
#     print("difficulty",w_c,cost, P)
#     print()

# plt.scatter(x,y,label="difficulty gb")

w_c_set = [0,1,2,4,4.5,5,5.5,6,8,10,100,1000]
x=[]
y=[]
for w_c in w_c_set:
    P = 0
    cost = 0
    for j in range(2,6):
        with open(f"benchmark/evoroute_r{j}-{w_c}.json", "r") as f:
            data = json.load(f)['kb']
            P += sum([o['P'] for o in data])/len(data)
            cost += sum([o['c'] for o in data])/len(data)
    x.append(cost/4)
    y.append(P/4)
    print("evoroute",w_c,cost, P)
    print()

plt.scatter(x,y,label="evoroute")

plt.legend()
plt.show()

x=[]
y=[]
w_c_set = [0,0.25,0.5,0.75,1]
for w_c in w_c_set:
    with open(f"benchmark/myselectordiff_random-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print(cost, P)
        print()
plt.scatter(x,y,label="random")

x=[]
y=[]
w_c_set = [0,100,250,500]
for w_c in w_c_set:
    with open(f"benchmark/myselectordiff_gb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print(cost, P)
        print()
plt.scatter(x,y,label="gb")
plt.legend()
plt.show()

x=[]
y=[]
w_c_set = [0.1,0.25,0.5,0.75,0.9,1]
for w_c in w_c_set:
    with open(f"benchmark/myselector_random-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print(cost, P)
        print()
plt.scatter(x,y,label="random")

x=[]
y=[]
w_c_set = [0,0.001,0.005,0.01,0.015,0.02,0.025,0.05,0.075,0.1,0.2]
for w_c in w_c_set:
    with open(f"benchmark/myselector_goodgenerators_w_c-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print("logistic good gens:", cost, P)
        print()

plt.scatter(x,y,label="logistic_good_gens")

w_c_set = [0,0.001,0.01,0.03,0.05,0.1,0.2,0.5,1,2]
x=[]
y=[]
for w_c in w_c_set:
    with open(f"benchmark/myselector_goodgenerators_gb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print("gb",w_c,cost, P)
        print()

plt.scatter(x,y,label="gb good gens")


x=[]
y=[]
w_c_set = [0.01,0.025,0.05,0.075,0.1,0.2]
for w_c in w_c_set:
    with open(f"benchmark/myselector_w_c-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print(cost, P)
        print()

plt.scatter(x,y,label="logistic")

w_c_set = [0,0.001,0.01,0.03,0.05,0.1,0.2,0.5]
x=[]
y=[]
for w_c in w_c_set:
    with open(f"benchmark/myselector_goodgenerators_xgb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print(cost, P)
        print()

plt.scatter(x,y,label="xgb good gens")

w_c_set = [0,0.001,0.01,0.03,0.05,0.1,0.2,0.5]
x=[]
y=[]
for w_c in w_c_set:
    with open(f"benchmark/myselector_goodgenerators_sf3_gb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print("gb",w_c,cost, P)
        print()

plt.scatter(x,y,label="gb good gens sf3")

x=[]
y=[]
w_c_set = [0.01,0.05,0.1,0.15,0.2,0.25,0.3,0.4,0.5,0.75,1]
for w_c in w_c_set:
    with open(f"benchmark/evoroute_w_c-{w_c}.json", "r") as f:
        data = json.load(f)['kb']
        P = sum([o['P'] for o in data])/len(data)
        cost = sum([o['c'] for o in data])/len(data)
        x.append(cost)
        y.append(P)
        print(cost, P)
        print()

plt.scatter(x,y,label="evoroute")

w_c_set=[0,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.92,0.94,0.96,0.98,1]
x=[]
y=[]
for w_c in w_c_set:
    with open(f"benchmark/myselectordiff_manual-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        unrolled = [FeatureEntry(**o) for i in data for o in i]
        P = sum([o[0]['P'] for o in data])/len(data)
        cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print("gb",w_c,cost, P)
        print()

plt.scatter(x,y,label="difficulty")
plt.legend()
plt.show()


x = []
y = []
w_c_set = [1,4,7,10,13]
for w_c in w_c_set:
    with open(f"benchmark/dmv_n+1-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print(xval,yval)
        
plt.scatter(x,y,label="fixed")
# plt.show()

w_c_set = [0.001,0.002,0.005,0.006,0.007,0.008,0.009,0.01,0.011,0.012,0.013,0.014,0.015]

x = []
y = []
for w_c in w_c_set:
    with open(f"benchmark/dmv_w_c-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print(xval,yval)
        
plt.scatter(x,y,label="logistic")
# plt.show()

w_c_set = [0,0.00001,0.0001,0.001,0.01,0.03,0.05,0.1,0.2,0.5]
x = []
y = []
for w_c in w_c_set:
    with open(f"benchmark/dmv_gb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print(xval,yval)
        
plt.scatter(x,y,label="gb")

x = []
y = []
w_c_set = [0.4,0.45,0.5,0.55,0.6,0.7,0.76,0.8]
for w_c in w_c_set:
    with open(f"benchmark/dmv_n+1-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print("n+1",xval,yval)
        
plt.scatter(x,y,label="n+1")
# plt.show()

w_c_set = [0.0,0.0001,0.0005,0.001,0.01,0.03,0.05,0.08]
x = []
y = []
for w_c in w_c_set:
    with open(f"benchmark/dmv_xgb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print(xval,yval)
        
plt.scatter(x,y,label='xgb')
plt.legend()
plt.show()



x = []
y = []
w_c_set = [1,4,7,10,13]
for w_c in w_c_set:
    with open(f"benchmark/dmv_25_fixed-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print(xval,yval)
        
plt.scatter(x,y,label="fixed")
# plt.show()

w_c_set = [0,0.00001,0.0001,0.001,0.01,0.03,0.05,0.1,0.2,0.5]
x = []
y = []
for w_c in w_c_set:
    with open(f"benchmark/dmv_25_gb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print("GB",xval,yval)
        
plt.scatter(x,y,label="gb")

w_c_set = [0,0.00001,0.0001,0.001,0.01,0.03,0.05,0.1,0.2,0.5]
x = []
y = []
for w_c in w_c_set:
    with open(f"benchmark/dmv_25_gbnoclip-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print(xval,yval)
        
plt.scatter(x,y,label="gbnoclip")

w_c_set = [0,0.001,0.0025,0.005,0.0075,0.01,0.015,0.02,0.025,0.05,0.075,0.1,0.2]
x = []
y = []
for w_c in w_c_set:
    with open(f"benchmark/dmv_25_w_c-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print("Logistic:",xval,yval)
        
plt.scatter(x,y,label="logistic")
# plt.show()


x = []
y = []
w_c_set = [0.4,0.45,0.5,0.55,0.6,0.7,0.76,0.8]
for w_c in w_c_set:
    with open(f"benchmark/dmv_25_n+1-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print("n+1",xval,yval)
        
plt.scatter(x,y,label="n+1")
# plt.show()

w_c_set = [0.0,0.0001,0.0005,0.001,0.01,0.03,0.05,0.08]
x = []
y = []
for w_c in w_c_set:
    with open(f"benchmark/dmv_25_xgb-{w_c}.json", "r") as f:
        data = json.load(f)
        data = data['kb']
        tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
        tmpq = [o[0]['P'] for o in data]
        print(sum([len(o) for o in data])/len(data)/2)
        xval = sum(tmpc)/len(data)
        yval = sum(tmpq)/len(data)
        x.append(xval)
        y.append(yval)
        print(xval,yval)
        
plt.scatter(x,y,label="xgb")
plt.legend()
plt.show()



def parse_result(result):
    result = result.splitlines()
    if (len(result) > 1):
        return result[-2]+"\n"+result[-1]
    elif len(result) == 1:
        return result[-1]
    else:
        print("splitlines error", result)
        return ""  
    
from datasets import load_dataset
import numpy as np

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("MathArena/aime_2026")
problems = list(ds['train']['problem'])
answers = list(ds['train']['answer'])
num_rows = 30
rows = [
    {k: v[i] for k, v in ds['train'][0:num_rows].items()}
    for i in range(num_rows)
]

with open(f"build_dataset/save_all.json", "r") as f:
    data = json.load(f)
    mydict = dict()
    for i in range(30):
        mydict[i] = dict()
        for o in data[i]:
            mydict[i][o['index']] = o
myset = set()
for i in mydict[28].values():
    myset.add(i['text'])

print(len(mydict[28]))
print(len(myset))
print(myset)
x=[]
y=[]
mymap = dict()
mycount = dict()
mycost = dict()
filter = dict()
filter[0] = np.linspace(0,0,30)
filter[1] = np.linspace(0,0,30)
countfilter = np.linspace(0,0,30)
with open(f"build_dataset/save_generators_2.json", "r") as f:
    data = json.load(f)
    for gen1 in [0,4]:
        for gen2 in [1,5]:
            for gen3 in [2,6]:
                for gen4 in [3,7]:
                    P = 0
                    length = 0
                    cost = 0
                    for i in range(30):
                        for k1 in range(2):
                            for k2 in range(2):
                                for k3 in range(2):
                                    # try:    
                                    try:
                                        textgen1 = parse_result(data[i]['answers'][gen1])
                                        textgen2 = parse_result(data[i]['answers'][gen2])
                                        textgen3 = parse_result(data[i]['answers'][gen3])
                                        textgen4 = parse_result(data[i]['answers'][gen4])
                                        match1 = re.search(r"\d+", textgen1)
                                        match2 = re.search(r"\d+", textgen2)
                                        match3 = re.search(r"\d+", textgen3)
                                        match4 = re.search(r"\d+", textgen4)
                                        result1 = int(match1.group())
                                        result2 = int(match2.group())
                                        # result3 = int(match3.group())
                                        # result4 = int(match4.group())
                                        answer = int(rows[i]['answer'])
                                    except:
                                        continue
                                        
                                    ind1 = k1*64+gen1*8+gen2
                                    ind2 = k2*64+gen3*8+gen4
                                    fil1 = mydict[i][ind1]
                                    fil2 = mydict[i][ind2]
                                    text1 = parse_result(fil1['text'])
                                    text2 = parse_result(fil2['text'])
                                    match1 = re.search(r"\d+", text1)
                                    if match1:
                                        ind1 = int(match1.group())
                                        if (result1 != result2 and (result1 == answer or result2 == answer)):
                                            countfilter[i] += 1
                                            if (result1 == answer and ind1 == 0):
                                                    filter[k1][i] += 1
                                            elif (result2 == answer and ind1 == 1):
                                                filter[k1][i] += 1
                                    else:
                                        continue

                                    match2 = re.search(r"\d+", text2)
                                    if match2:
                                        ind2 = int(match2.group())
                                    else:
                                        continue
                                    # print(ind1)
                                    if (ind1 < 0 or ind1 >= 2 or ind2 < 0 or ind2 >= 2):
                                        continue
                                    ind3 = k3*64+[gen1,gen2][ind1]*8+[gen3,gen4][ind2]
                                    fil3 = mydict[i][ind3]
                                    if not fil3['text']:
                                        continue
                                    text3 = parse_result(fil3['text'])
                                    match3 = re.search(r"\d+", text3)
                                    if match3:
                                        ind3 = int(match3.group())
                                    else:
                                        continue
                                    gen = [gen1,gen2][ind1] if ind3 == 0 else [gen3,gen4][ind2]
                                    textgen = parse_result(data[i]['answers'][gen])
                                    match = re.search(r"\d+", textgen)
                                    # if match:
                                    result = int(match.group())
                                    if result == int(rows[i]['answer']):
                                        P += 1
                                    length += 1
                                    tmpcost = data[i]['costs'][gen1]+data[i]['costs'][gen2]+data[i]['costs'][gen3]+data[i]['costs'][gen4]
                                    tmpcost /= 4
                                    cost += tmpcost
                                    # except:
                                    #     print("Exception")
                    ind = gen1//4 + gen2//4 * 2 + gen3//4 * 4 + gen4//4*8
                    num_good_generators = gen1//4+gen2//4+gen3//4+gen4//4
                    mymap[num_good_generators] = mymap.get(num_good_generators, 0)+P
                    mycount[num_good_generators] = mycount.get(num_good_generators, 0)+length
                    mycost[num_good_generators] = mycost.get(num_good_generators, 0)+cost
                    # x.append(num_good_generators)
                    # y.append(P/length)

for i in range(5):
    print(i, mycost[i]/mycount[i], mymap[i]/mycount[i])
    x.append(mycost[i]/mycount[i])
    y.append(mymap[i]/mycount[i])
plt.scatter(x,y)
plt.show()

difficulty_scores = [0.6498, 0.6236, 0.6138, 0.6533, 0.6171, 0.7849, 0.5515, 0.6935, 0.5836, 0.4934,
      0.5542, 0.4922, 0.5647, 0.6573, 0.4436, 0.7134, 0.5769, 0.5208, 0.622,  0.588,
      0.7133, 0.6116, 0.5187, 0.7381, 0.3723, 0.6744, 0.6204, 0.4974, 0.4964, 0.5473]

for i in range(30):
    if (countfilter[i] == 0):
        filter[0][i] = -1
        filter[1][i] = -1
    else:
        filter[0][i] /= countfilter[i]/2
        filter[1][i] /= countfilter[i]/2
# plt.scatter(difficulty_scores, filter[0])
plt.scatter(difficulty_scores,filter[1])
plt.show()


solved1 = np.linspace(0,0,30)
with open("build_dataset/save_singlemodel-gptoss.json", "r") as f:
    counter = 0
    data = json.load(f)
    for i in range(30):
        o = data[i]['answers'][0]
        text = parse_result(o)
        match = re.search(r"\d+", text)
        if match:
            ind = int(match.group())
            if ind == int(rows[i]['answer']):
                counter += 1
                solved1[i] = 1
print(counter/30)

solved = np.linspace(0,0,30)
with open("build_dataset/save_singlemodel-geminilow.json", "r") as f:
    counter = 0
    data = json.load(f)
    for i in range(30):
        o = data[i]['answers'][0]
        text = parse_result(o)
        match = re.search(r"\d+", text)
        if match:
            ind = int(match.group())
            if ind == int(rows[i]['answer']):
                counter += 1
                solved[i] = 1
print(counter/30)
plt.scatter(np.linspace(0,30,30),(solved+solved1)/2)
# plt.scatter(np.linspace(0,30,30),solved1)
plt.show()

x=[]
y=np.linspace(0,0,30)
for i in range(2,6):
    with open(f"build_dataset/save_generators_{i}.json", "r") as f:
        data = json.load(f)
        
        for i in range(30):
            rate = 0
            for j in range(4):
                try:
                    text1 = data[i]['answers'][j]
                    text1 = parse_result(text1)
                    match1 = re.search(r"\d+", text1)
                    if match1:
                        ind1 = int(match1.group())
                    else:
                        continue
                
                    if (ind1 == int(rows[i]['answer'])):
                        rate += 1
                except:
                    pass
            y[i] += rate/4

y /= 4
plt.scatter(difficulty_scores,y)
# plt.show()

x=[]
y2=np.linspace(0,0,30)
for i in range(2,6):
    with open(f"build_dataset/save_generators_{i}.json", "r") as f:
        data = json.load(f)
        
        for i in range(30):
            rate = 0
            for j in range(4,8):
                try:
                    text1 = data[i]['answers'][j]
                    text1 = parse_result(text1)
                    match1 = re.search(r"\d+", text1)
                    if match1:
                        ind1 = int(match1.group())
                    else:
                        continue
                
                    if (ind1 == int(rows[i]['answer'])):
                        rate += 1
                except:
                    pass
            y2[i] += rate/4

from sklearn.linear_model import HuberRegressor
from scipy.stats import spearmanr
y2 /= 4
# plt.scatter(difficulty_scores,y2)
linreg = HuberRegressor()
linreg.fit([[o] for o in difficulty_scores], y)
pred = linreg.predict([[0.3],[0.8]])
plt.plot([0.3,0.8], [pred[0],pred[1]])
linreg = HuberRegressor()
linreg.fit([[o] for o in difficulty_scores], y2)
pred = linreg.predict([[0.3],[0.8]])
plt.plot([0.3,0.8], [pred[0],pred[1]])
plt.show()

print((np.array(y)+np.array(y2))/2)
print(y)
print(y2)

corr, p_value = spearmanr(difficulty_scores, y)
print(f"Spearman correlation coefficient: {corr}")
print(f"P-value: {p_value}")