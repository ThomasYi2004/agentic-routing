import itertools
import re

import matplotlib.pyplot as plt
import json

from matplotlib.typing import ColorType
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from agent_route.agents.select_models import FeatureEntry
from sklearn.linear_model import LinearRegression, LogisticRegression

from datasets import load_dataset
import numpy as np

from sklearn.linear_model import HuberRegressor
from scipy.stats import spearmanr

# kb = []
# kb_path = f"knowledge_base/save_features_imo.json"
# with open(kb_path, "r") as f:
#     data = json.load(f)
#     for o in data:
#         tmp = [FeatureEntry(**o[0]) for _ in range(7)]
#         for d in o:
#             tmp[d['id']]=(FeatureEntry(**d))
#         kb.append(tmp)

# kb_path = "knowledge_base/equal_answers_features.json"
# with open(kb_path, "r") as f:
#     data = json.load(f)
# # print(data)
# equal_answers = set((str(o[0]),str(o[1])) for o in data)
# print(equal_answers)

# for entry in kb:
#     for i in range(4,7):
#         if (entry[i].output_1,entry[i].output_2) in equal_answers:
#             entry[i].percentage_agree = 1
#             print(i,"equal")
#         else:
#             entry[i].percentage_agree = 0.5
#             print(i,"unequal")

# kb = [[o.__dict__ for o in tmp_kb] for tmp_kb in kb]
# with open("knowledge_base/save_features_imo_new.json", "w") as f:
#     json.dump(kb,f)



# for entry in kb:
#     if ()

# difficulty_scores=[0.658, 0.524, 0.508, 0.599, 0.590, 0.699, 0.329, 0.564, 0.442, 0.412,
#    0.390, 0.498, 0.497, 0.474, 0.329, 0.642, 0.470, 0.335, 0.687, 0.507,
#    0.710, 0.541, 0.261, 0.599, 0.330, 0.693, 0.474, 0.452, 0.308, 0.237]

# SOLVE_GEMINI_3F_LOW_25 = np.array([
#     1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.75, 1.0, 0.0, 0.0,
#     0.5, 0.75, 0.75, 1.0, 0.0, 1.0, 0.75, 0.25, 1.0, 1.0,
#     1.0, 1.0, 0.25, 1.0, 1.0, 1.0, 0.75, 1.0, 0.0, 0.0, 
# ])
# SOLVE_GPT_OSS_20B_25 = np.array([
#     1.0, 1.0, 0.75, 0.25, 1.0, 1.0, 1.0, 1.0, 0.0, 0.25,
#     0.25, 0.5, 0.25, 0.25, 0.0, 1.0, 0.0, 0.25, 1.0, 0.75,
#     0.25, 1.0, 0.0, 0.75, 0.5, 0.25, 0.0, 0.0, 0.0, 0.0,
# ])
# from sklearn.linear_model import LinearRegression
# linreg = LinearRegression()
# linreg.fit([[o] for o in difficulty_scores], SOLVE_GEMINI_3F_LOW_25)
# pred = linreg.predict([[0.3],[0.8]])
# plt.plot([0.3,0.8], [pred[0],pred[1]])
# linreg = LinearRegression()
# linreg.fit([[o] for o in difficulty_scores], SOLVE_GPT_OSS_20B_25)
# pred = linreg.predict([[0.3],[0.8]])
# plt.plot([0.3,0.8], [pred[0],pred[1]])
# plt.scatter(difficulty_scores, SOLVE_GPT_OSS_20B_25)
# plt.show()

def scatter_myselector(w_c_set, start, end, path, label):
    x=[]
    y=[]
    for w_c in w_c_set:
        P = 0
        cost = 0
        for j in range(start,end):
            with open(path.format(j=j, w_c=w_c), "r") as f:
                data = json.load(f)
                data = data['kb']
                unrolled = [FeatureEntry(**o) for i in data for o in i]
                P += sum([o[0]['P'] for o in data])/len(data)
                cost += sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost/(end-start))
        y.append(P/(end-start))
        print("difficulty",w_c,cost, P)
        print()

    plt.scatter(x,y,label=label)


def parse_result(result):
    result = result.splitlines()
    if (len(result) > 1):
        return result[-2]+"\n"+result[-1]
    elif len(result) == 1:
        return result[-1]
    else:
        print("splitlines error", result)
        return ""  

#available options: set({"dmv_difficulty","difficulty", "difficulty_single_run","myselector","dmv","full_dataset","filter_analysis","single_llm","generator_analysis"})
interested = set({"difficulty"})

if ("imo" in interested):
    w_c_set=[0,0.25,0.5,0.75,1]
    x=[]
    y=[]
    for w_c in w_c_set:
        with open(f"benchmark/imo_random-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P = sum([o[0]['P'] for o in data])/len(data)
            cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print("difficulty gb gb 3cv",w_c,cost, P)
        print()


    plt.plot(x,y,label="random")

    w_c_set=[-1000000,0,2,4,6,8,10,12,14,16,18,20,50,1000000]
    x=[]
    y=[]
    for w_c in w_c_set:
        with open(f"benchmark/imo_gb_simplegb-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P = sum([o[0]['P'] for o in data])/len(data)
            cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print("gb",w_c,cost, P)
        print()


    plt.plot(x,y,label="gb gb")

    w_c_set=[-1000000,0,2,4,5,6,8,10,12,14,16,18,20,50,1000000]
    x=[]
    y=[]
    for w_c in w_c_set:
        with open(f"benchmark/imo_gb_simplegb_new-{w_c}.json", "r") as f:
            data = json.load(f)
            data = data['kb']
            unrolled = [FeatureEntry(**o) for i in data for o in i]
            P = sum([o[0]['P'] for o in data])/len(data)
            cost = sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost)
        y.append(P)
        print("difficulty gb gb 3cv",w_c,cost, P)
        print()


    plt.plot(x,y,label="gb gb new")

    w_c_set=[-1000000,0,20,30,40,50,1000000]
    x=[]
    y=[]
    for w_c in w_c_set:
        P = 0
        cost = 0
        with open(f"benchmark/evoroute_imo-{w_c}.json", "r") as f:
            data = json.load(f)['kb']
            P += sum([o['P'] for o in data])/len(data)
            cost += sum([o['c'] for o in data])/len(data)
        x.append(cost)
        y.append(P)
        print("evoroute",w_c,cost, P)
        print()

    plt.plot(x,y, label="evoroute", linestyle = '--')

    plt.xlabel("Average cost per node (usd)")
    plt.ylabel("Avg accuracy")
    plt.title("Accuracy (vs) Cost")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.show()

if ("dmv_difficulty" in interested):
    x = []
    y = []
    x.append(0.019406943333333335)
    y.append(0.7933333333333333)
    w_c_set = [0,2,6,8,20,30,30.0000001,30.1,30.5,31,31.5,32,34,36,38,40,60,80,100,1000]
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/dmv_gb_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
                    tmpq = [o[0]['P'] for o in data]
                    print(sum([len(o) for o in data])/len(data)/2)
                    xval = sum(tmpc)/len(data)
                    yval = sum(tmpq)/len(data)
                    P += yval
                    cost += xval
        x.append(cost/10)
        y.append(P/10)
        print("dmv gb", w_c, cost, P)
    plt.plot(x,y,label="adaptive router")

    x = []
    y = []
    w_c_set = [1,4,7,10,13]
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/dmv_fixed_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
                    tmpq = [o[0]['P'] for o in data]
                    print(sum([len(o) for o in data])/len(data)/2)
                    xval = sum(tmpc)/len(data)
                    yval = sum(tmpq)/len(data)
                    P += yval
                    cost += xval
        x.append(cost/10)
        y.append(P/10)
        print("dmv gb", w_c, cost, P)
            
    plt.plot(x,y,label="fixed", linestyle="--")

    x=[]
    y=[]
    w_c_set = [0.4,0.45,0.5,0.55,0.6,0.7,0.76,0.8]
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/dmv_n+1_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
                    tmpq = [o[0]['P'] for o in data]
                    print(sum([len(o) for o in data])/len(data)/2)
                    xval = sum(tmpc)/len(data)
                    yval = sum(tmpq)/len(data)
                    P += yval
                    cost += xval
        x.append(cost/10)
        y.append(P/10)
        print("dmv gb", w_c, cost, P)
    x.append(.019406943333333335)
    y.append(.7933333333333333)
    plt.plot(x,y,label="confidence", linestyle=":")

    # x = []
    # y = []
    # w_c_set=[0,2,4,6,8,10,20,30,40,50]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if (j-i+5)%5 < 3:
    #                 continue
    #             with open(f"benchmark/dmv_linreg_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)
    #                 data = data['kb']
    #                 tmpc = [o['cost'] for d in data for o in d if o['id']%3 == 0]
    #                 tmpq = [o[0]['P'] for o in data]
    #                 print(sum([len(o) for o in data])/len(data)/2)
    #                 xval = sum(tmpc)/len(data)
    #                 yval = sum(tmpq)/len(data)
    #                 P += yval
    #                 cost += xval
    #     x.append(cost/10)
    #     y.append(P/10)
    #     print("dmv gb", w_c, cost, P)
            
    # plt.plot(x,y,label="linear", linestyle="-",marker='o')

    plt.legend()
    plt.xlabel("Average cost per node (usd)")
    plt.ylabel("Avg accuracy")
    plt.title("Accuracy (vs) Cost")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.show()


if ("difficulty" in interested):
    # w_c_set=[0,0.2,0.4,0.6,0.8,1]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_random_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="random")

    w_c_set=[0,0.25,0.5,0.75,1]
    x=[]
    y=[]
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if i == j:
                    continue
                with open(f"benchmark/myselectordiff_random_cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    unrolled = [FeatureEntry(**o) for i in data for o in i]
                    P += sum([o[0]['P'] for o in data])/len(data)
                    cost += sum([o.cost for o in unrolled])/len(unrolled)
        x.append(cost/20)
        y.append(P/20)
        print("random cv",w_c,cost, P)
        print()

    plt.plot(x,y,label="random cv", linestyle=':')

    # w_c_set=[0,0.5,0.6,0.7,0.8,0.9,0.92,0.94,0.96,0.98,1]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_manual_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty")

    # w_c_set=[0,0.5,0.6,0.7,0.8,0.9,0.92,0.94,0.96,0.98,1]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_manual_goodfilter_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty good filter")

    # w_c_set=[0,0.5,0.6,0.7,0.8,0.9,0.92,0.94,0.96,0.98,1]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_manual_badfilter_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty bad filter")

    # w_c_set=[0,6,8,10,50,100,1000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_linreg_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty linreg")

    # w_c_set=[0,6,8,10,12,14,16,18,20,30,40,50,100,1000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_log_gb_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty log gb")

    # w_c_set=[0,10,12,14,16,18,20,50]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_log_xgb_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty log xgb")

    # w_c_set=[0,10,12,14,16,18,20,50]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_log_log_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty log log")

    # w_c_set=[0,10,12,14,16,18,20,50]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_log_simplegb_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty log simple_gb")

    # w_c_set=[0,10,12,14,16,18,20,50]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/myselectordiff_log_gb_ancestors_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)
    #             data = data['kb']
    #             unrolled = [FeatureEntry(**o) for i in data for o in i]
    #             P += sum([o[0]['P'] for o in data])/len(data)
    #             cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("difficulty",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty log gb ancestors")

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

    # w_c_set = [0,1,2,5,8,10,100,1000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/evoroute_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)['kb']
    #             P += sum([o['P'] for o in data])/len(data)
    #             cost += sum([o['c'] for o in data])/len(data)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("evoroute",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="evoroute")

    # w_c_set = [0,10,50,100,1000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if (i == j):
    #                 continue
    #             with open(f"benchmark/evoroute_cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)['kb']
    #                 P += sum([o['P'] for o in data])/len(data)
    #                 cost += sum([o['c'] for o in data])/len(data)
    #     x.append(cost/20)
    #     y.append(P/20)
    #     print("evoroute",w_c,cost, P)
    #     print()

    # plt.plot(x,y,label="evoroute cv", linestyle="-.")

    # w_c_set = [0,10,50,100,1000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if (i == j):
    #                 continue
    #             with open(f"benchmark/evoroute_cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)['kb']
    #                 P += sum([o['P'] for o in data])/len(data)
    #                 cost += sum([o['c'] for o in data])/len(data)
    #     x.append(cost/20)
    #     y.append(P/20)
    #     print("evoroute",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="evoroute nopareto cv")

    # w_c_set=[0,10,12,14,16,18,20,50]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/evoroute_nosim_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)['kb']
    #             P += sum([o['P'] for o in data])/len(data)
    #             cost += sum([o['c'] for o in data])/len(data)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("evoroute",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="evoroute no similarity")

    # w_c_set=[0,10,12,14,16,18,20,50,10000000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for j in range(2,6):
    #         with open(f"benchmark/evoroute_nopareto_r{j}-{w_c}.json", "r") as f:
    #             data = json.load(f)['kb']
    #             P += sum([o['P'] for o in data])/len(data)
    #             cost += sum([o['c'] for o in data])/len(data)
    #     x.append(cost/4)
    #     y.append(P/4)
    #     print("evoroute",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="evoroute no pareto")

    # w_c_set = [0,0.25,0.5,0.75,1]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if (j-i+5)%5 < 3:
    #                 continue
    #             with open(f"benchmark/random_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)['kb']
    #                 P += sum([o['P'] for o in data])/len(data)
    #                 cost += sum([o['c'] for o in data])/len(data)
    #     x.append(cost/10)
    #     y.append(P/10)
    #     print("evoroute",w_c,cost, P)
    #     print()
    
    # plt.plot(x,y, label="random 3cv", linestyle = '--')

    w_c_set = [-10000,0,10,20,30,40,50,100,1000]
    x=[]
    y=[]
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/evoroute_3cvn_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)['kb']
                    P += sum([o['P'] for o in data])/len(data)
                    cost += sum([o['c'] for o in data])/len(data)
        x.append(cost/10)
        y.append(P/10)
        print("evoroute",w_c,cost, P)
        print()

    plt.plot(x,y, label="evoroute 3cv", linestyle = '--')

    # w_c_set=[-1000000,0,10,12,14,16,18,20,50,1000000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if i == j:
    #                 continue
    #             with open(f"benchmark/myselectordiff_log_log_cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)
    #                 data = data['kb']
    #                 unrolled = [FeatureEntry(**o) for i in data for o in i]
    #                 P += sum([o[0]['P'] for o in data])/len(data)
    #                 cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/20)
    #     y.append(P/20)
    #     print("difficulty log log cv",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty log log cv")

    w_c_set=[-1000000,0,10,12,14,16,18,20,50,1000000]
    x=[]
    y=[]
    count = 0
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/myselectordiff_log_log_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    unrolled = [FeatureEntry(**o) for i in data for o in i]
                    P += sum([o[0]['P'] for o in data])/len(data)
                    cost += sum([o.cost for o in unrolled])/len(unrolled)
                    count += 1
        x.append(cost/10)
        y.append(P/10)
        print("difficulty log log 3cv",w_c,cost, P)
        print()
    print(count)
    plt.plot(x,y,label="difficulty log log 3cv", linestyle=(0, (5, 5)))

    w_c_set=[-1000000,0,10,12,14,16,18,20,50,1000000]
    x=[]
    y=[]
    count = 0
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/myselectordiff_gb_simplegb_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    unrolled = [FeatureEntry(**o) for i in data for o in i]
                    P += sum([o[0]['P'] for o in data])/len(data)
                    cost += sum([o.cost for o in unrolled])/len(unrolled)
                    count += 1
        x.append(cost/10)
        y.append(P/10)
        print("difficulty gb simplegb 3cv",w_c,cost, P)
        print()
    print(count)

    plt.plot(x,y,label="difficulty gb simplegb 3cv", linestyle=(0, (5, 5)))

    w_c_set=[-1000000,0,10,12,14,16,18,20,50,1000000]
    x=[]
    y=[]
    count = 0
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/myselectordiff_gb_simplegb_25_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    unrolled = [FeatureEntry(**o) for i in data for o in i]
                    P += sum([o[0]['P'] for o in data])/len(data)
                    cost += sum([o.cost for o in unrolled])/len(unrolled)
                    count += 1
        x.append(cost/10)
        y.append(P/10)
        print("difficulty gb simplegb 3cv",w_c,cost, P)
        print()
    print(count)

    plt.plot(x,y,label="difficulty gb simplegb 25 3cv", linestyle=(0, (5, 5)))

    # w_c_set=[-1000000,0,10,12,14,16,18,20,50,1000000]
    # x=[]
    # y=[]
    # count = 0
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if (j-i+5)%5 < 3:
    #                 continue
    #             with open(f"benchmark/myselectordiff_gb_simplegb_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)
    #                 data = data['kb']
    #                 unrolled = [FeatureEntry(**o) for i in data for o in i]
    #                 P += sum([o[0]['P'] for o in data])/len(data)
    #                 cost += sum([o.cost for o in unrolled])/len(unrolled)
    #                 count += 1
    #     x.append(cost/10)
    #     y.append(P/10)
    #     print("difficulty gb simplegb 3cv",w_c,cost, P)
    #     print()
    # print(count)

    # plt.plot(x,y,label="difficulty gb simplegbwcost 3cv", linestyle="dotted")

    # w_c_set=[-1000000,0,10,12,14,16,18,20,50,1000000]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if i == j:
    #                 continue
    #             with open(f"benchmark/myselectordiff_log_gb_cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)
    #                 data = data['kb']
    #                 unrolled = [FeatureEntry(**o) for i in data for o in i]
    #                 P += sum([o[0]['P'] for o in data])/len(data)
    #                 cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/20)
    #     y.append(P/20)
    #     print("difficulty log gb cv",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty log gb cv")

    # w_c_set=[0,0.5,0.6,0.7,0.8,0.9,0.95,0.98,1]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     P = 0
    #     cost = 0
    #     for i in range(1,6):
    #         for j in range(1,6):
    #             if i == j:
    #                 continue
    #             with open(f"benchmark/myselectordiff_manual_cv_t{i}_r{j}-{w_c}.json", "r") as f:
    #                 data = json.load(f)
    #                 data = data['kb']
    #                 unrolled = [FeatureEntry(**o) for i in data for o in i]
    #                 P += sum([o[0]['P'] for o in data])/len(data)
    #                 cost += sum([o.cost for o in unrolled])/len(unrolled)
    #     x.append(cost/20)
    #     y.append(P/20)
    #     print("difficulty log log cv",w_c,cost, P)
    #     print()

    # plt.scatter(x,y,label="difficulty manual cv")

    w_c_set=[-1000000,0,5,10,12,14,16,18,20,30,40,50,1000000]
    x=[]
    y=[]
    count = 0
    for w_c in w_c_set:
        P = 0
        cost = 0
        for i in range(1,6):
            for j in range(1,6):
                if (j-i+5)%5 < 3:
                    continue
                with open(f"benchmark/myselectordiff_gb_gb_3cv_t{i}_r{j}-{w_c}.json", "r") as f:
                    data = json.load(f)
                    data = data['kb']
                    unrolled = [FeatureEntry(**o) for i in data for o in i]
                    P += sum([o[0]['P'] for o in data])/len(data)
                    cost += sum([o.cost for o in unrolled])/len(unrolled)
                    count += 1
        x.append(cost/10)
        y.append(P/10)
        print("difficulty gb gb 3cv",w_c,cost, P)
        print()
    print(count)


    plt.plot(x,y,label="gb g 3cv")

    plt.xlabel("Average cost per node (usd)")
    plt.ylabel("Avg accuracy")
    plt.title("Accuracy (vs) Cost")
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.show()

if ("difficulty_single_run" in interested):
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

if ("myselector" in interested):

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

    plt.scatter(x,y,label="logistic")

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

    plt.scatter(x,y,label="gb")


    # x=[]
    # y=[]
    # w_c_set = [0.01,0.025,0.05,0.075,0.1,0.2]
    # for w_c in w_c_set:
    #     with open(f"benchmark/myselector_w_c-{w_c}.json", "r") as f:
    #         data = json.load(f)
    #         data = data['kb']
    #         unrolled = [FeatureEntry(**o) for i in data for o in i]
    #         P = sum([o[0]['P'] for o in data])/len(data)
    #         cost = sum([o.cost for o in unrolled])/len(unrolled)
    #         x.append(cost)
    #         y.append(P)
    #         print(cost, P)
    #         print()

    # plt.scatter(x,y,label="logistic")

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

    plt.scatter(x,y,label="xgb")

    # w_c_set = [0,0.001,0.01,0.03,0.05,0.1,0.2,0.5]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     with open(f"benchmark/myselector_goodgenerators_sf3_gb-{w_c}.json", "r") as f:
    #         data = json.load(f)
    #         data = data['kb']
    #         unrolled = [FeatureEntry(**o) for i in data for o in i]
    #         P = sum([o[0]['P'] for o in data])/len(data)
    #         cost = sum([o.cost for o in unrolled])/len(unrolled)
    #         x.append(cost)
    #         y.append(P)
    #         print("gb",w_c,cost, P)
    #         print()

    # plt.scatter(x,y,label="gb good gens sf3")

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

    # w_c_set=[0,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.92,0.94,0.96,0.98,1]
    # x=[]
    # y=[]
    # for w_c in w_c_set:
    #     with open(f"benchmark/myselectordiff_manual-{w_c}.json", "r") as f:
    #         data = json.load(f)
    #         data = data['kb']
    #         unrolled = [FeatureEntry(**o) for i in data for o in i]
    #         P = sum([o[0]['P'] for o in data])/len(data)
    #         cost = sum([o.cost for o in unrolled])/len(unrolled)
    #         x.append(cost)
    #         y.append(P)
    #         print("gb",w_c,cost, P)
    #         print()

    # plt.scatter(x,y,label="difficulty")
    plt.legend()
    plt.show()

if ("dmv" in interested):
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

if ("full_dataset" in interested):
    ds = load_dataset("MathArena/aime_2026")
    problems = list(ds['train']['problem'])
    answers = list(ds['train']['answer'])
    num_rows = 30
    rows = [
        {k: v[i] for k, v in ds['train'][0:num_rows].items()}
        for i in range(num_rows)
    ]


    x=[]
    y=[]
    mymap = dict()
    mycount = dict()
    mycost = dict()
    filter = dict()
    filter[0] = np.linspace(0,0,30)
    filter[1] = np.linspace(0,0,30)
    countfilter = np.linspace(0,0,30)
    gen_values = [0, 4]
    gen2_values = [1, 5]
    gen3_values = [2, 6]
    gen4_values = [3, 7]
    k_values = [0, 1]
    for j in range(2,6):
        with open(f"build_dataset/save_all_{j}.json", "r") as f:
            data = json.load(f)
            mydict = dict()
            for i in range(30):
                mydict[i] = dict()
                for o in data[i]:
                    mydict[i][o['index']] = o
        myset = set()
        for i in mydict[28].values():
            myset.add(i['text'])
        with open(f"build_dataset/save_generators_{j}.json", "r") as f:
            data = json.load(f)

            # Using itertools.product to create the Cartesian product
            for gen1, gen2, gen3, gen4 in itertools.product(gen_values, gen2_values, gen3_values, gen4_values):
                P = 0
                length = 0
                cost = 0
                for i in range(30):
                    for k1, k2, k3 in itertools.product(k_values, repeat=3):   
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
                            result3 = int(match3.group())
                            result4 = int(match4.group())
                            answer = int(rows[i]['answer'])
                            
                            ind1 = k1*64+gen1*8+gen2
                            ind2 = k2*64+gen3*8+gen4
                            fil1 = mydict[i][ind1]
                            fil2 = mydict[i][ind2]
                            text1 = parse_result(fil1['text'])
                            text2 = parse_result(fil2['text'])
                        except:
                            continue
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
                            if (result3 != result4 and (result3 == answer or result4 == answer)):
                                countfilter[i] += 1
                                if (result1 == answer and ind1 == 0):
                                    filter[k2][i] += 1
                                elif (result2 == answer and ind1 == 1):
                                    filter[k2][i] += 1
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
                        if match:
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
difficulty_scores = [0.1379, 0.3793, 0.4138, 0.2414, 0.2759, 0.0000, 0.8621, 0.3103, 0.6897, 0.7241, 0.7586, 0.5172, 0.4828, 0.5517,
  0.8966, 0.1724, 0.5862, 0.7931, 0.1034, 0.4483, 0.0345, 0.3448, 0.9655, 0.2069, 0.8276, 0.0690, 0.6207, 0.6552,
  0.9310, 1.0000]

if ("filter_analysis" in interested):
    arr = []
    for i in range(30):
        if (countfilter[i] == 0):
            arr.append(i)
            filter[0][i] = -1
            filter[1][i] = -1
        else:
            filter[0][i] /= countfilter[i]/2
            filter[1][i] /= countfilter[i]/2
    arr.reverse()
    for i in arr:
        difficulty_scores.pop(i)
        filter[0] = np.delete(filter[0],i)
        filter[1] = np.delete(filter[1],i)
    # print(len(difficulty_scores),len(filter[0]),len(filter[1]))
    linreg = LinearRegression()
    linreg.fit([[o] for o in difficulty_scores], filter[0])
    pred = linreg.predict([[0.3],[0.8]])
    plt.plot([0.3,0.8], [pred[0],pred[1]])
    linreg = LinearRegression()
    linreg.fit([[o] for o in difficulty_scores], filter[1])
    pred = linreg.predict([[0.3],[0.8]])
    plt.plot([0.3,0.8], [pred[0],pred[1]])
    plt.scatter(difficulty_scores, filter[0])
    plt.show()
    linreg = LinearRegression()
    linreg.fit([[o] for o in difficulty_scores], filter[0])
    pred = linreg.predict([[0.3],[0.8]])
    plt.plot([0.3,0.8], [pred[0],pred[1]])
    linreg = LinearRegression()
    linreg.fit([[o] for o in difficulty_scores], filter[1])
    pred = linreg.predict([[0.3],[0.8]])
    plt.plot([0.3,0.8], [pred[0],pred[1]])
    plt.scatter(difficulty_scores,filter[1])
    plt.scatter(difficulty_scores,filter[1])
    plt.show()


if ("single_llm" in interested):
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

if ("generator_analysis" in interested):
    # x=[]
    # y=np.linspace(0,0,30)
    # y_cost = np.linspace(0,0,30)
    # with open(f"knowledge_base/gptoss_25.json", "r") as f:
    #     data = json.load(f)
        
    #     for i in range(30):
    #         rate = 0
    #         tot_cost = 0
    #         for j in range(8):
    #             try:
    #                 text1 = data[i]['answers'][j]
    #                 text1 = parse_result(text1)
    #                 match1 = re.search(r"\d+", text1)
    #                 if match1:
    #                     ind1 = int(match1.group())
    #                 else:
    #                     continue
                    
    #                 if (ind1 == int(rows[i]['answer'])):
    #                     rate += 1
    #                 tot_cost += float(data[i]['costs'][j])
    #             except:
    #                 pass
    #         y[i] += rate
    #         y_cost[i] += tot_cost

    # y /= 8
    # y_cost /= 8
    # print(", ".join([str(o) for o in y]))
    # print(sum(y))
#     difficulty_scores=[0.6997323,  0.41280502, 0.7049997,  0.7611431,  0.7515221,  0.6552777,
#  0.5890565,  0.7666905,  0.75783247, 0.5902957,  0.6477878,  0.6445665,
#  0.48358643, 0.5478348,  0.60193527, 0.55997574, 0.6994697,  0.5140012,
#  0.6545652,  0.3877262,  0.47147492, 0.68928885, 0.5581692,  0.75584275,
#  0.69762146, 0.49740496, 0.5530734,  0.7013365,  0.5878556,  0.7031392 ]
    difficulty_scores = [0.6667, 0.5274, 0.5076, 0.6101, 0.5975, 0.7176, 0.3160, 0.5648, 0.4402, 0.4055, 0.3852, 0.4992, 0.5055,
     0.4826, 0.3152, 0.6468, 0.4758, 0.3276, 0.6962, 0.5069, 0.7161, 0.5493, 0.2627, 0.6174, 0.3213, 0.6972,
     0.4727, 0.4551, 0.3001, 0.2209]
    # plt.scatter(difficulty_scores, y)
    # linreg = HuberRegressor()
    # linreg.fit([[o] for o in difficulty_scores], y)
    # pred = linreg.predict([[0.3],[0.8]])
    # plt.plot([0.3,0.8], [pred[0],pred[1]])
    # linreg = HuberRegressor()
    # plt.show()

    # difficulty_scores = [0.6498, 0.6236, 0.6138, 0.6533, 0.6171, 0.7849, 0.5515, 0.6935, 0.5836, 0.4934,
    #   0.5542, 0.4922, 0.5647, 0.6573, 0.4436, 0.7134, 0.5769, 0.5208, 0.622,  0.588,
    #   0.7133, 0.6116, 0.5187, 0.7381, 0.3723, 0.6744, 0.6204, 0.4974, 0.4964, 0.5473]
    difficulty_scores = [0.550, 0.708, 0.504, 0.556, 0.492, 0.602, 0.539, 0.628, 0.340, 0.504,
   0.563, 0.591, 0.680, 0.416, 0.425, 0.369, 0.498, 0.349, 0.592, 0.640,
   0.401, 0.536, 0.483, 0.390, 0.442, 0.466, 0.574, 0.599, 0.512, 0.273,
   0.516, 0.433, 0.379, 0.355, 0.478, 0.295, 0.475, 0.430, 0.310, 0.424,
   0.326, 0.365, 0.456, 0.520, 0.329, 0.312, 0.391, 0.587, 0.431, 0.395,
   0.471, 0.335, 0.215, 0.463, 0.340, 0.433, 0.333, 0.331, 0.320, 0.385,
   0.370, 0.284, 0.467, 0.421, 0.449, 0.466, 0.568, 0.465, 0.219, 0.354,
   0.453, 0.338, 0.486, 0.533, 0.367, 0.377, 0.470, 0.501, 0.541, 0.458,
   0.416, 0.537, 0.435, 0.474, 0.405, 0.523, 0.465, 0.342, 0.464, 0.420,
   0.525, 0.395, 0.471, 0.420, 0.388, 0.545, 0.567, 0.371, 0.589, 0.391]
    with open("build_dataset/correct_answers.json", "r") as f:
        data = json.load(f)
    correct_answers = set(data)
    x=[]
    y=np.linspace(0,0,100)
    y_cost = np.linspace(0,0,100)
    for i in range(1,2):
        with open(f"build_dataset/save_imo_{i}.json", "r") as f:
            data = json.load(f)
            
            for i in range(100):
                rate = 0
                tot_cost = 0
                for j in range(4,8):
                    try:
                        text1 = data[i]['answers'][j]
                        # text1 = parse_result(text1)
                        # match1 = re.search(r"\d+", text1)
                        # if match1:
                        #     ind1 = int(match1.group())
                        # else:
                        #     continue
                        
                        # if (ind1 == int(rows[i]['answer'])):
                        #     rate += 1
                        if (text1 in correct_answers):
                            rate += 1
                        tot_cost += float(data[i]['costs'][j])
                    except:
                        pass
                y[i] += rate/4
                y_cost[i] += tot_cost/4

    s = ""
    for i in y:
        s += str(i)
        s += ", "
    print(s)
    print(sum(y))
    plt.scatter(difficulty_scores,y)
    corr, p_value = spearmanr(difficulty_scores, y)
    print(f"Spearman correlation coefficient: {corr}")
    print(f"P-value: {p_value}")
    plt.show()

    x=[]
    y2=np.linspace(0,0,30)
    y2_cost = np.linspace(0,0,30)
    for i in range(2,6):
        with open(f"build_dataset/save_generators_{i}.json", "r") as f:
            data = json.load(f)
            
            for i in range(30):
                rate = 0
                tot_cost = 0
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
                        tot_cost += float(data[i]['costs'][j])
                    except:
                        pass
                y2[i] += rate/4
                y2_cost[i] += tot_cost/4



    y2 /= 4
    y2_cost /= 4
    plt.scatter(difficulty_scores,y2)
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

    corr, p_value = spearmanr(difficulty_scores, y2)
    print(f"Spearman correlation coefficient: {corr}")
    print(f"P-value: {p_value}")

    linreg = LinearRegression()
    linreg.fit([[o] for o in difficulty_scores], y_cost)
    pred = linreg.predict([[0.3],[0.8]])
    plt.plot([0.3,0.8], [pred[0],pred[1]])
    linreg = LinearRegression()
    linreg.fit([[o] for o in difficulty_scores], y2_cost)
    pred = linreg.predict([[0.3],[0.8]])
    plt.plot([0.3,0.8], [pred[0],pred[1]])
    plt.scatter(difficulty_scores, y_cost)
    plt.scatter(difficulty_scores,y2_cost)
    plt.show()