import json
from agent_route.agents.select_models import KBEntry
from agent_route.load_model_config import load_model_config

from datasets import load_dataset
import numpy as np

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("Maxwell-Jia/AIME_2024")
problems = list(ds['train']['Problem'])
answers = list(ds['train']['Answer'])
num_rows = 30
rows = [
    {k: v[i] for k, v in ds['train'][0:num_rows].items()}
    for i in range(num_rows)
]
# print(ds['train'][0:2].items())
print(rows)

solver = load_model_config("configs/models/agents/genselect-agent.yaml")

# p1 = r"""A line in the plane is called \\emph{sunny} if it is not parallel to any of the $x$-axis, the $y$-axis, or the line $x+y=0$.

# Let $n \ge 3$ be a given integer. Determine all nonnegative integers $k$ such that there exist $n$ distinct lines in the plane satisfying both of the following:
# \begin{itemize}
#     \item for all positive integers $a$ and $b$ with $a+b\le n+1$, the point $(a,b)$ lies on at least one of the lines; and
#     \item exactly $k$ of the $n$ lines are sunny.
# \end{itemize}"""
kb_path = "knowledge_base/save.json"
kb = []
count = 0
correct = np.linspace(0, 0, 31, dtype=int)
total_cost = 0
for solver_response in solver.solve_batch(rows, np.linspace(0, 30, 31, dtype=int), np.linspace(0, 0, 31, dtype=int)):

    # print(solver_response.conversation)
    print(solver_response.correct_solve)
    total_cost += solver_response.detailed_cost["cost"]
    # print(answers[solver_response.idx])
    # print(solver_response.tmp_kb)
    kb.extend(solver_response.tmp_kb)
    if solver_response.correct_solve:
        correct[solver_response.idx] = 1
        count += 1

objects = [o.__dict__ for o in kb]
print("num correct:", count)
with open(kb_path, "w") as f:
    json.dump(objects, f)

models = [o.l for o in kb]

p=0.5

with open(f"benchmark/results_p-{p}.json", "w") as f:
    json.dump({"p": p, "correct": correct.tolist(), "num_correct": count, "total_cost": total_cost, "models": models}, f)

print(correct)

# kb = [KBEntry(**d) for d in data]
# print(kb)