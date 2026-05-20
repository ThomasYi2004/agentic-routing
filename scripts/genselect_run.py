import json
from agent_route.agents.select_models import KBEntry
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

ds = load_dataset("Hwilner/imo-answerbench")
num_rows = len(ds['train'])
rows = [
    {k: v[i] for k, v in ds['train'][0:num_rows].items()}
    for i in range(0,len(ds['train']),4)
]
# print(ds['train'][0:2].items())
# print(rows)

solver = load_model_config("configs/models/agents/genselect-agent-imo.yaml")

# p1 = r"""A line in the plane is called \\emph{sunny} if it is not parallel to any of the $x$-axis, the $y$-axis, or the line $x+y=0$.

# Let $n \ge 3$ be a given integer. Determine all nonnegative integers $k$ such that there exist $n$ distinct lines in the plane satisfying both of the following:
# \begin{itemize}
#     \item for all positive integers $a$ and $b$ with $a+b\le n+1$, the point $(a,b)$ lies on at least one of the lines; and
#     \item exactly $k$ of the $n$ lines are sunny.
# \end{itemize}"""
kb_path = "knowledge_base/evoroute_features_imo.json"
kb = []
correct = np.linspace(0, 0, 100, dtype=int)
cost = np.linspace(0, 0, 100, dtype=int)
fail = np.linspace(0, 0, 100, dtype=int)
count_models = [{} for _ in range(100)]
for solver_response in solver.solve_batch(rows, np.linspace(0, 100, 101, dtype=int), np.linspace(0, 0, 101, dtype=int),dataset=None):

    cost[solver_response.idx] = solver_response.detailed_cost["cost"]
    fail[solver_response.idx] = solver_response.fail
    # tmp_kb = [o.__dict__ for o in solver_response.tmp_kb]
    # kb.append(tmp_kb)
    kb.extend(solver_response.tmp_kb)
    count_models[solver_response.idx] = solver_response.count_models
    if solver_response.correct_solve:
        correct[solver_response.idx] = 1

objects = [o.__dict__ for o in kb]
# objects = kb
print("num correct:", sum(correct))
print(correct)
with open(kb_path, "w") as f:
    json.dump(objects, f)

# models = [o.l for o in kb]

# p=0.5

# with open(f"benchmark/evoroute_p-{p}.json", "w") as f:
#     json.dump({"p": p, "correct": correct.tolist(), "num_correct": int(sum(correct)), "cost": cost.tolist(), "total_cost": float(sum(cost)), "fail": fail.tolist(), "kb": objects}, f)
