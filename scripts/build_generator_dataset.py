import json
from agent_route.agents.select_models import KBEntry, FeatureEntry
from agent_route.load_model_config import load_model_config

from datasets import load_dataset
import numpy as np

# Login using e.g. `huggingface-cli login` to access this dataset

ds = load_dataset("Hwilner/imo-answerbench")
num_rows = len(ds['train'])
rows = [
    {k: v[i] for k, v in ds['train'][0:num_rows].items()}
    for i in range(0,len(ds['train']),4)
]
print(rows)
print(len(rows))

solver = load_model_config("configs/models/agents/singlellm.yaml")
kb_path = "build_dataset/correct_answers.json"

# kb = [KBEntry(**d) for d in data]
correct_answers = set([])
kb = [[] for _ in range(100)]
correct = np.linspace(0, 0, 100, dtype=int)
# cost = np.linspace(0, 0, 30, dtype=int)
fail = np.linspace(0, 0, 100, dtype=int)
count_models = [{} for _ in range(100)]
costs = [[] for _ in range(100)]
not_str = []
for solver_response in solver.solve_batch(rows, np.linspace(0, 100, 101, dtype=int), np.linspace(0, 0, 101, dtype=int),dataset=1):

    cost =solver_response.costs
    costs[solver_response.idx] = cost
    # cost[solver_response.idx] = cost
    kb[solver_response.idx] = {"answers":solver_response.answers, "costs":cost}
    for s in solver_response.answers:
        correct_answers.add(str(s))
        if type(s) != str:
            not_str.append(s)

print(costs)
print([sum(i) for i in costs])
print(sum([sum(i) for i in costs]))
print("Not str:",not_str)

with open(kb_path, "w") as f:
    json.dump(list(correct_answers), f)


# with open(f"benchmark/customselector2_w_c-{w_c}.json", "w") as f:
#     json.dump({"w_c": w_c, "correct": correct.tolist(), "num_correct": int(sum(correct)), "cost": cost.tolist(), "total_cost": float(sum(cost)), "fail": fail.tolist(), "kb": new_kb}, f)