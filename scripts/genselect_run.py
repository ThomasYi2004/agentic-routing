import json
from agent_route.load_model_config import load_model_config

from datasets import load_dataset
import numpy as np

# Login using e.g. `huggingface-cli login` to access this dataset
ds = load_dataset("Maxwell-Jia/AIME_2024")
problems = list(ds['train']['Problem'])
answers = list(ds['train']['Answer'])
rows = [
    {k: v[i] for k, v in ds['train'][0:2].items()}
    for i in range(2)
]
# print(len(rows))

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
for solver_response in solver.solve_batch(rows, np.linspace(0, 4, 5, dtype=int), np.linspace(0, 0, 5, dtype=int)):

    print(solver_response.conversation)
    print(solver_response.correct_solve)
    print(answers[solver_response.idx])
    # print(solver_response.tmp_kb)
    kb.extend(solver_response.tmp_kb)
    if solver_response.correct_solve:
        count += 1

objects = [o.__dict__ for o in kb]
print("num correct:", count)
with open(kb_path, "w") as f:
    json.dump(objects, f)