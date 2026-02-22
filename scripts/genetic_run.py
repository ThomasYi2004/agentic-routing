import json
from agent_route.agents.select_models import KBEntry
from agent_route.load_model_config import load_model_config

from datasets import load_dataset
import numpy as np
# from test import model,tokenizer
# from sentence_transformers import SentenceTransformer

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
# import matplotlib.pyplot as plt
# res = []
# # embedding_model = SentenceTransformer("all-MiniLM-L6-v2")
# for i in range(30):
#     result = model(tokenizer(
#         problems[i],
#         return_tensors="pt",
#         add_special_tokens=True,
#         max_length=512,
#         padding="max_length",
#         truncation=True,
#     ))
#     features = [result['creativity_scope'][0], result['reasoning'][0], result['contextual_knowledge'][0], result['number_of_few_shots'][0], result['domain_knowledge'][0], result['constraint_ct'][0]]
#     res.append(np.dot(features,[0.34473186, 0.06209006, -0.05595354, -0.02879512, 0.14553843, 0.08378619]))
    # tmp = np.array(embedding_model.encode(problems[i], normalize_embeddings=True)).reshape(-1)
    # res.append(np.dot(tmp, np.array(json.load(open("knowledge_base/difficulty_weights.json", "r")))))

# print(res)
# plt.plot(np.linspace(0, 29, 30, dtype=int), res)
# plt.show()


solver = load_model_config("configs/models/agents/genetic-agent.yaml")

# # p1 = r"""A line in the plane is called \\emph{sunny} if it is not parallel to any of the $x$-axis, the $y$-axis, or the line $x+y=0$.

# # Let $n \ge 3$ be a given integer. Determine all nonnegative integers $k$ such that there exist $n$ distinct lines in the plane satisfying both of the following:
# # \begin{itemize}
# #     \item for all positive integers $a$ and $b$ with $a+b\le n+1$, the point $(a,b)$ lies on at least one of the lines; and
# #     \item exactly $k$ of the $n$ lines are sunny.
# # \end{itemize}"""
kb_path = "knowledge_base/genetics.json"
kb = []
correct = np.linspace(0, 0, 30, dtype=int)
cost = np.linspace(0, 0, 30, dtype=int)
fail = np.linspace(0, 0, 30, dtype=int)
count_models = [{} for _ in range(30)]
for solver_response in solver.solve_batch(rows, np.linspace(0, 30, 31, dtype=int), np.linspace(0, 0, 31, dtype=int)):

    cost[solver_response.idx] = solver_response.detailed_cost["cost"]
    fail[solver_response.idx] = solver_response.fail
    kb.append(solver_response.entry)
    if solver_response.correct_solve:
        correct[solver_response.idx] = 1

objects = [o.__dict__ for o in kb]
# print(objects)
# print("num correct:", sum(correct))
with open(kb_path, "w") as f:
    json.dump(objects, f)

# models = [o.l for o in kb]

# p=0.5

# with open(f"benchmark/results_p-{p}.json", "w") as f:
#     json.dump({"p": p, "correct": correct.tolist(), "num_correct": int(sum(correct)), "cost": cost.tolist(), "total_cost": float(sum(cost)), "models": models, "fail": fail.tolist(), "count_models": count_models}, f)

print(correct)