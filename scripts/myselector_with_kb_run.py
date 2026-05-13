import json
from agent_route.agents.select_models import KBEntry, FeatureEntry
from agent_route.load_model_config import load_model_config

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
# print(ds['train'][0:2].items())
# print(rows)

solver = load_model_config("configs/models/agents/genselect-agent.yaml")

# p1 = r"""A line in the plane is called \\emph{sunny} if it is not parallel to any of the $x$-axis, the $y$-axis, or the line $x+y=0$.

# Let $n \ge 3$ be a given integer. Determine all nonnegative integers $k$ such that there exist $n$ distinct lines in the plane satisfying both of the following:
# \begin{itemize}
#     \item for all positive integers $a$ and $b$ with $a+b\le n+1$, the point $(a,b)$ lies on at least one of the lines; and
#     \item exactly $k$ of the $n$ lines are sunny.
# \end{itemize}"""

# kb = [KBEntry(**d) for d in data]
num_train = 3
w_c_set=[-1000000,0,10,12,14,16,18,20,50,1000000]
for i in range(1,6):
    kb = []
    for k in range(num_train):
        kb_path = f"knowledge_base/save_features_difficulty_25_{(i+k-1)%5+1}.json"
        with open(kb_path, "r") as f:
            data = json.load(f)
            for o in data:
                tmp = []
                for d in o:
                    tmp.append(FeatureEntry(**d))
                kb.append(tmp)

    for j in range(1,6):
        if (j-i+5)%5 < num_train:
            continue
        for w_c in w_c_set:
            # print(w_c)
            correct = np.linspace(0, 0, 30, dtype=int)
            cost = np.linspace(0, 0, 30, dtype=int)
            fail = np.linspace(0, 0, 30, dtype=int)
            count_models = [{} for _ in range(30)]
            new_kb = []
            for solver_response in solver.solve_batch(rows, np.linspace(0, 30, 31, dtype=int), np.linspace(0, 0, 31, dtype=int), kb=kb,w_c=w_c, dataset=j):

                cost[solver_response.idx] = solver_response.detailed_cost["cost"]
                fail[solver_response.idx] = solver_response.fail
                tmp_kb = [o.__dict__ for o in solver_response.tmp_kb]
                new_kb.append(tmp_kb)
                # new_kb.append(solver_response.tmp_kb)
                count_models[solver_response.idx] = solver_response.count_models
                if solver_response.correct_solve:
                    correct[solver_response.idx] = 1

            # p = 0.65
            # models = [o.l for o in new_kb]
            data.extend(new_kb)
            print(sum(cost)/30)
            print(correct)
            print(sum(correct))
            # kb_path = "knowledge_base/save_features2.json"
            #saved with w_c=0.05
            # with open(kb_path,"w") as f:
            #     json.dump(data, f)
            with open(f"benchmark/myselectordiff_gb_simplegbwcost_{num_train}cv_t{i}_r{j}-{w_c}.json", "w") as f:
                json.dump({"w_c": w_c, "correct": correct.tolist(), "num_correct": int(sum(correct)), "cost": cost.tolist(), "total_cost": float(sum(cost)), "fail": fail.tolist(), "kb": new_kb}, f)