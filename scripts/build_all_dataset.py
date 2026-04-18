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

# print(rows)


kb_path = "build_dataset/save_generators_2.json"
with open(kb_path, "r") as f:
    data = json.load(f)
solver = load_model_config("configs/models/agents/build_dataset.yaml")
kb_path = "build_dataset/save_all_2.json"

# kb = [KBEntry(**d) for d in data]
kb = [[] for _ in range(30)]
correct = np.linspace(0, 0, 30, dtype=int)
costs = [0 for _ in range(30)]
fail = np.linspace(0, 0, 30, dtype=int)
count_models = [{} for _ in range(30)]
cost = 0
try:
    for solver_response in solver.solve_batch(rows, np.linspace(0, 30, 31, dtype=int), np.linspace(0, 0, 31, dtype=int), kb=data):

        costs[solver_response.idx] = solver_response.detailed_cost['cost']

        # costs[solver_response.idx] = cost
        kb[solver_response.idx] = solver_response.answers
finally:
    # print(costs)
    # print([sum(i) for i in costs])
    # print(sum([sum(i) for i in costs]))
    print(costs)
    print(sum(costs))

    with open(kb_path, "w") as f:
        json.dump(kb, f)


# with open(f"benchmark/customselector2_w_c-{w_c}.json", "w") as f:
#     json.dump({"w_c": w_c, "correct": correct.tolist(), "num_correct": int(sum(correct)), "cost": cost.tolist(), "total_cost": float(sum(cost)), "fail": fail.tolist(), "kb": new_kb}, f)