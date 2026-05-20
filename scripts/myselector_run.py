import json
from agent_route.agents.select_models import KBEntry, FeatureEntry
from agent_route.load_model_config import load_model_config

from datasets import load_dataset
import numpy as np

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("MathArena/aime_2025")
problems = list(ds['train']['problem'])
answers = list(ds['train']['answer'])
num_rows = 2
rows = [
    {k: v[i] for k, v in ds['train'][0:num_rows].items()}
    for i in range(num_rows)
]

ds = load_dataset("Hwilner/imo-answerbench")
num_rows = len(ds['train'])
rows = [
    {k: v[i] for k, v in ds['train'][0:num_rows].items()}
    for i in range(0,len(ds['train']),4)]
# print(ds['train'][0:2].items())
# print(rows)

solver = load_model_config("configs/models/agents/genselect-agent-imo.yaml")

# p1 = r"""A line in the plane is called \\emph{sunny} if it is not parallel to any of the $x$-axis, the $y$-axis, or the line $x+y=0$.

# Let $n \ge 3$ be a given integer. Determine all nonnegative integers $k$ such that there exist $n$ distinct lines in the plane satisfying both of the following:
# \begin{itemize}
#     \item for all positive integers $a$ and $b$ with $a+b\le n+1$, the point $(a,b)$ lies on at least one of the lines; and
#     \item exactly $k$ of the $n$ lines are sunny.
# \end{itemize}"""

# kb = [KBEntry(**d) for d in data]
kb = [[] for _ in range(100)]
correct = np.linspace(0, 0, 100, dtype=int)
costs = np.linspace(0, 0, 100, dtype=int)
fail = np.linspace(0, 0, 100, dtype=int)
count_models = [{} for _ in range(100)]
node_outputs = [[] for _ in range(100)]
for i in range(1,2):
    kb_path = f"knowledge_base/save_features_imo.json"
    for solver_response in solver.solve_batch(rows, np.linspace(0, 100, 101, dtype=int), np.linspace(0, 0, 101, dtype=int),w_c=1,dataset=None):

        costs[solver_response.idx] = solver_response.detailed_cost["cost"]
        fail[solver_response.idx] = solver_response.fail
        tmp_kb = [o.__dict__ for o in solver_response.tmp_kb]
        kb[solver_response.idx] = tmp_kb
        # new_kb.append(solver_response.tmp_kb)
        count_models[solver_response.idx] = solver_response.count_models
        node_outputs[solver_response.idx]=(solver_response.node_outputs)
        if solver_response.correct_solve:
            correct[solver_response.idx] = 1

    with open(kb_path, "w") as f:
        json.dump(kb, f)
    with open("knowledge_base/node_outputs_imo.json", "w") as f:
        json.dump(node_outputs,f)
    w_c = 0.05
    # p = 0.65
    # models = [o.l for o in new_kb]
    print(costs)
    print(correct)
    print(sum(correct))
    print(sum(costs))
    # with open(f"benchmark/customselector_test.json", "w") as f:
    #     json.dump({"w_c": w_c, "correct": correct.tolist(), "num_correct": int(sum(correct)), "cost": cost.tolist(), "total_cost": float(sum(cost)), "fail": fail.tolist(), "kb": kb}, f)