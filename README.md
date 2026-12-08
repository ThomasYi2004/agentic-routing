# Agentic Routing

**Cost-aware model routing inside multi-step LLM agents.**

Agentic scaffolds for math reasoning (generate several candidate solutions, compare them, pick a winner) usually run every step on the same model. This project gives each step its own *model selector*. The selector decides, per node, whether to call a cheap model, a strong model, or no model, and it can use the problem's estimated difficulty and what the earlier nodes produced. The goal is to keep the accuracy of an all-strong-model agent while spending much less.

<p align="center">
  <img src="docs/images/image-14.png" width="70%" alt="Accuracy vs. cost of different routing strategies">
  <br>
  <em>Accuracy (y) vs. average cost per problem (x) on AIME-style problems for several routing strategies, compared with the EvoRoute baseline.</em>
</p>

## Features

- **Graph-based agent runtime.** An agent is a DAG of nodes (`Generator`, `Filter`, `Decision`, `Stop`, …). `Graph` resolves dependencies and runs ready nodes in parallel on a thread pool, and it writes a checkpoint after every step.
- **Routing kept apart from the scaffold.** Every node holds a `Selector` (`src/agent_route/agents/select_models.py`), so the same agent can run with any routing policy:
  | Selector | Idea |
  |---|---|
  | `EvoSelector` | EvoRoute-style baseline: k-NN over a knowledge base of past runs (embedding similarity), with a trade-off between accuracy, cost and latency |
  | `MySelector` | Feature-based router that uses problem difficulty, agreement between upstream answers and ancestor models, with gradient-boosted / logistic models trained on the knowledge base |
  | `DMVSelector` | Router for the DMV (dynamic majority vote) agent that decides when to stop sampling |
  | `GeneticSelector` | Genetic search over model assignments |
  | `ManualSelector`, `BitwiseSelector`, `NoneSelector` | Fixed assignments, exhaustive enumeration, and replay of pre-generated outputs |
- **Agents:** GenSelect (parallel generators followed by pairwise filters), DMV (sequential sampling with early stopping), genetic, self-check, static math agent, single-LLM baseline and more (`src/agent_route/agents/`).
- **Offline replay.** All generations can be pre-computed once (`build_dataset/`) and replayed, so routing policies can be benchmarked over many seeds and cost weights without new API calls.
- **Difficulty estimation.** Predicts problem difficulty from the problem text using embeddings, fine-tuned DeBERTa and stacked regressors (`difficulty_estimation/`, `difficulty_estimator/`). The prediction is a routing feature.
- **Multi-provider API client.** OpenAI, Google, Together, OpenRouter, DeepSeek, xAI, GLM or any OpenAI-compatible endpoint, with cost tracking per call.
- **Web visualizer.** A small Flask app that draws an agent's execution graph from its checkpoint, with each node's model, output and cost.

## Repository layout

```
src/agent_route/
  agents/          agent scaffolds, Graph runtime, node components, selectors
  tools/           code execution (Docker), knowledge-base query, paper search, answer submission
  api_client.py    unified LLM client with cost accounting
configs/
  models/          per-model configs (provider, pricing, sampling params)
  agents/          scaffold configs (prompts, #generators, selectors)
scripts/           experiment entry points (*_run.py, *_with_kb_run.py) and plot.py
build_dataset/     pre-generated model outputs for offline replay
knowledge_base/    features / past runs used to train the routers
difficulty_estimation/, difficulty_estimator/   difficulty prediction experiments
web/               checkpoint visualizer (Flask)
docker/            sandbox image for code execution
docs/images/       result plots
```

## Getting started

Requires Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/<you>/agentic-routing.git
cd agentic-routing
uv sync
```

Put API keys in a `.env` file in the project root. Only the providers your model configs use need a key:

```env
OPENAI_API_KEY=...
GOOGLE_API_KEY=...
OPENROUTER_API_KEY=...
TOGETHER_API_KEY=...
DEEPSEEK_API_KEY=...
```

Each model config in `configs/models/*.yaml` names its provider through the `api:` field. For a self-hosted OpenAI-compatible endpoint, use `api: custom` with `base_url` and `api_key_env`.

Some datasets (e.g. `MathArena/aime_2026`) are gated on Hugging Face. Run `huggingface-cli login` before using them.

### Running an agent

```bash
uv run scripts/example_run.py          # single agent on a sample problem
uv run scripts/genselect_run.py        # GenSelect agent on AIME
uv run scripts/dmv_run.py              # DMV agent on AIME
```

### Benchmarking routers with a knowledge base

The `*_with_kb_run.py` scripts do k-fold cross-validation. Each fold trains the selector on knowledge-base files from some runs and evaluates on held-out runs, sweeping the cost weight `w_c`. Results go to `benchmark/*.json`:

```bash
uv run scripts/myselector_with_kb_run.py
uv run scripts/plot.py                 # accuracy-vs-cost plots
```

### Code execution sandbox

Tools that run code use Docker:

```bash
docker build -t agent-docker docker/
```

### Visualizing a run

Agents write checkpoints to `agent_checkpoints/`. To browse them:

```bash
uv run web/server.py   # then open http://localhost:5000
```

### Paper search (optional)

The paper-search tool reads PDFs with an OCR model served by vLLM, for example:

```bash
vllm serve deepseek-ai/DeepSeek-OCR --tensor-parallel-size 2 --max-model-len 8192 \
  --logits_processors vllm.model_executor.models.deepseek_ocr:NGramPerReqLogitsProcessor \
  --no-enable-prefix-caching --mm-processor-cache-gb 0
```

## Writing your own selector

Subclass `Selector` and implement `choose_model`. Return the name of a model from the pool, or `None` to skip the node:

```python
from agent_route.agents.select_models import Selector

class CheapFirstSelector(Selector):
    def choose_model(self, query, input_list, role, node_nr):
        # input_list holds the upstream nodes (their outputs, models and costs)
        return self.model_pool[0]

    def process_response(self, response_data, input_list, cost, duration, role, query, P, client, id, node, **kwargs):
        pass  # optionally record feedback for learning
```

Then register it in the agent's `SELECTOR_CLASSES` and refer to it by name in the scaffold config.

## Selected results

| Difficulty estimate vs. per-problem accuracy (weak / strong model) | Filter effectiveness (weak / strong model) |
|---|---|
| <img src="docs/images/image.png" width="48%"> <img src="docs/images/image-1.png" width="48%"> | <img src="docs/images/image-3.png" width="48%"> <img src="docs/images/image-2.png" width="48%"> |

## Acknowledgements

Builds on an agent-routing codebase from the SRI Lab at ETH Zurich.

## License

MIT. See [LICENSE](LICENSE).
