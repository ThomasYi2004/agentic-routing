# Bachelor Thesis Progress Report: Agentic Routing for Mathematical Problem Solving

**Student:** Tianjian Yi  
**Supervisor:** Jasper Dekoninck, Kazuki Egashira
**Date:** April 2026  

---

## 1. Introduction and Motivation

TODO

---

## 2. System Architecture

### 2.1 Graph Execution Framework

The core abstraction is a **directed acyclic graph (DAG)** of LLM calls (`Graph` class, `src/agent_route/agents/graph.py`). Each node in the graph performs a single role — generation, filtering, or decision-making — and edges encode data dependencies. The framework handles:

- **Parallel execution** via a thread pool, launching all nodes whose dependencies are satisfied simultaneously up to a configurable concurrency limit.
- **Checkpointing**: after each node completes its LLM call, a JSON checkpoint is written so that runs can be resumed and individual steps replayed.
- **Pre-generated response replay**: to enable fast, cost-free benchmarking across many routing configurations, all LLM responses for a fixed dataset can be pre-computed once and saved to disk (`build_dataset/save_all_*.json`). Subsequent benchmark runs load these responses instead of making live API calls, making it practical to sweep dozens of hyperparameter combinations.

Each node has a `component_class` (Generator, Filter, Decision, Stop), a `model_selector` that decides which LLM to invoke, and lifecycle methods (`prepare_query`, `process_response`, `format_response`). The model selector is deliberately decoupled from the node and agent logic, making it straightforward to plug in new routing strategies without modifying the graph structure.

### 2.2 Agent Pool and API Clients

An `AgentPool` manages parallel execution across multiple problem instances in a batch. The `APIClient` abstracts over different model providers (OpenAI, Anthropic, Together AI), exposing a uniform interface for submitting queries and receiving structured cost information (token counts and USD cost).

---

## 3. Agents

Two distinct agent architectures have been implemented and benchmarked, each representing a different structural approach to combining multiple LLM calls.

### 3.1 GenselectAgent

The `GenselectAgent` implements a **tournament tree** over solutions. Given a budget of `num_solves` generator nodes, it constructs a balanced tree of filter nodes below them, where each filter node receives a group of `comparison_size` solutions from its children and selects the best one. The result propagates upward until a single winning solution remains.

The roles are:
- **Generator nodes**: each independently prompts the assigned LLM to solve the problem from scratch.
- **Filter nodes**: each receives the solutions produced by its children and uses the assigned LLM to judge which is most likely correct, returning an index.

This structure gives `O(log n)` depth and allows all generators at the same level to run in parallel. The model selector determines which LLM each node uses.

### 3.2 DMVAgent (Dynamic Majority Voting)

The `DMVAgent` implements **sequential majority voting with learned early stopping**. Rather than generating all solutions upfront, it adds generators one at a time. After each generator produces a solution, a `Decision` node aggregates all votes cast so far (tracking answer frequencies across the entire run) and decides whether the current majority is confident enough to terminate. If the stopping criterion is not met, the next generator is launched otherwise, the agent is stopped.

---

## 4. Model Selectors

The `Selector` abstraction (`src/agent_route/agents/select_models.py`) defines the interface that every routing policy must implement: `choose_model(query, input_list, role, node_nr)` and `process_response(...)` for updating internal state after each node completes.

### 4.1 GenselectSelector (Baseline)

A simple threshold rule: if the total length of the prompt and all available inputs is below a threshold, use the weak model; otherwise use the strong model. This represents a minimal, hand-coded routing heuristic.

### 4.2 EvoSelector (EvoRoute)

EvoRoute is the primary baseline to improve upon. It maintains a **knowledge base** of per-node experience entries (`KBEntry`), each recording the model used (`l`), the semantic embedding of the query (`e`), the role (`i`), the cost (`c`), the latency (`d`), and the correctness signal (`P`).

At decision time, it:
1. Retrieves relevant entries from the KB by **semantic similarity** (cosine similarity between the current query's embedding and stored embeddings) and by matching role.
2. Computes per-model statistics (mean performance, cost, latency) over the retrieved neighborhood.
3. Filters to the **Pareto-optimal** set of models (those not dominated on all three dimensions simultaneously).
4. Applies **Thompson sampling** via a Normal-Inverse-Gamma conjugate model to sample a utility value for each Pareto-optimal model, selecting the model with the highest sampled utility `w_p * P - w_c * c - w_d * d`.

This balances exploration (trying under-sampled models) with exploitation (using models known to perform well on similar problems). Sentence embeddings are computed using the `all-MiniLM-L6-v2` model.

### 4.3 GeneticSelector

An alternative approach inspired by genetic algorithms. A problem's model assignment is encoded as a **binary genome** of length `num_nodes`, where each bit selects one of the two available models for the corresponding node. Before solving a problem, the genome for the current run is derived by:
1. Retrieving prior solutions from the KB, filtered to a Pareto-optimal set based on semantic similarity to the current problem.
2. Performing **crossover** between two selected prior genomes (with selection probability proportional to a softmax over fitness scores).
3. Applying **mutation** with a rate that scales with the distance between the current problem and the selected parents (more distant problems → higher mutation rate, reflecting greater uncertainty).

While theoretically motivated, benchmarks showed this approach does not outperform EvoRoute, likely because the genome space is too large to search effectively with the amount of available data and the problem-to-problem diversity is high.

### 4.4 MySelector (CustomSelector)

`MySelector` is the primary novel contribution being developed. It takes a more direct supervised learning approach. For each node, it uses a supervised learning technique (linear, logistic, gradient boosting) trained on a feature vector extracted from the current graph state to predict the expected quality (`P`) and cost (`c`) of invoking each candidate model, then selects the model maximizing `P - w_c * c`.

The features used are:
- The **percentage agreement** among the solutions produced by prior nodes in the current run — a strong signal of whether the problem has already been solved correctly.
- The **per-model costs** of ancestor nodes.
- The **identity** (weak/strong) of ancestor nodes' selected models.
- A **difficulty score** for the current problem, pre-computed by an external difficulty estimator.

For generator nodes with no prior context (the first set of nodes), the selector instead uses the difficulty score and pre-computed per-problem accuracy estimates for each model to decide the optimal number of strong-model generators to include.

The knowledge base for MySelector stores `FeatureEntry` objects, each recording the features at the time of the decision alongside the observed outcome. This allows the GBR to train on growing experience across multiple benchmark runs.

We have tried both using only the features of the direct parents and also using the features of all predecessor nodes. Perhaps surprisingly, there has not been a big change in performance.

Also, splitting up the features into multiple dimensions ([cost * 1_{model == 0}, cost * 1_{model == 1}, model] for all predecessors and also adding percentage agree) has not shown significant performance benefits over just simply using cost and model as features.

### 4.5 DMV Stopping


The stopping criterion is learned from a knowledge base of prior runs: We predict the quality cost tradeoff for all possible stopping points that are further or equal than the current stopping point. For that, we use a gradient-boosted regressor that predicts the probability that the output, if we were to stop at this point, is correct (as a function of the vote ratio and the cost so far), and stopping is triggered when there is no future stopping point that has better cost quality tradeoff than stopping at the current point.
Here, the gradient-boosted regressor has better quality than simple logistic regression. It has also been shown that this generalizes to training sets different from the test set.
The cost estimation works by taking the current average cost of the generations and adding it proportionally to the number of generations used. Since we currently just use a single model, this is the best way of predicting the cost. 
The approach of simulating all future stopping points and only stopping if there is no better stopping point than the one right now was said to be optimal in some sense (based on prior work on paper "A Unified Approach to Routing and Cascading for LLMs").
This approach also shows slight performance gains over the baseline method. For that, we used a simple method of computing the maximum agreement score thus far and dividing by the number of generators. If this value exceeds some threshold, we stop.

---

## 5. Difficulty Estimation

A separate sub-project (`difficulty_estimator/`) builds a standalone difficulty predictor. Given the raw text of a math problem, it predicts the expected solve rate (probability that a given model produces the correct answer). This provides a problem-level prior that MySelector can use before any in-context signals (e.g., percentage agreement) are available.

### Training setup

The predictor is trained on **`lm-provers/FineProofs-SFT`** (4,281 math competition problems from AoPS and Olympiads across categories including Number Theory, Geometry, Combinatorics, and Algebra). The regression target is `qwen3-4b-thinking-reward@128`, a reward-model score that serves as a continuous difficulty proxy (mean 0.464, std 0.357). All models are evaluated under 5-fold cross-validation (seed 42) and ranked by Spearman correlation, which captures rank ordering of difficulty rather than absolute value.

### Model comparison (`final.py`)

A hierarchy of models was evaluated, ranging from trivial baselines to learned representations:

| Model | Spearman |
|---|---|
| B0 Global mean | −0.023 |
| B1 Category-mean | +0.272 |
| B4 Length features + Ridge | +0.408 |
| gte-Qwen2-7B-instruct + MLP (MSE + rank loss) | +0.571 |
| **gte-Qwen2-7B-instruct + Ridge** | **+0.588** |

More elaborate models (DeBERTa fine-tunes, XGBoost stacks, simplex hill-climb blends over 14 base models) push CV Spearman up to +0.574, but those gains do not transfer to AIME 2026.

### Transfer to AIME 2026 (`aime_transfer.py`)

The estimator is applied zero-shot to AIME 2026. The strongest embedding model — **`Alibaba-NLP/gte-Qwen2-7B-instruct` + Ridge** — is refitted on the full FineProofs training set and used to predict a difficulty score for each of the 30 AIME 2026 problems. Predictions are validated by correlating against empirical per-problem solve rates of two models (GPT-OSS-20B-low and Gemini-3-Flash-low, 16 samples each) on AIME 2026.

### Winning pipeline — what it does and why it works

The strongest difficulty signal on AIME 2026 comes from a deliberately simple zero-shot transfer:

1. **Embed** each problem with `Alibaba-NLP/gte-Qwen2-7B-instruct` (mean pooling over the full problem with the model's instruct prefix) → 3584-d vector.
2. **L2-normalize** the embedding.
3. **Rank-transform** the FineProofs target `qwen3-4b-thinking-reward@128` to `[0,1]` so the regressor predicts a percentile rather than a raw reward.
4. **Fit Ridge** (α swept in `{1, 2, 4, 8, 16, 32}`) on the FineProofs-SFT training set.
5. *(Optional)* concatenate 9 z-scored lexical features (char/word/digit counts, `$`/`\`/`(`/`{`/`\n`/long-word counts) before Ridge — a small but consistent gain.
6. **Predict** on AIME 2026 and score Spearman against the two empirical solve-rate arrays.

No AIME data enters training: the transfer is purely FineProofs → AIME 2026.

### SOTA embedder comparison on AIME 2026

Average Spearman of the better of `Ridge(emb)` / `Ridge(emb+lex)` against GPT-OSS-20B-low and Gemini-3-Flash-low solve rates:

| Embedder (year) | avg ρ |
|---|---|
| **`Alibaba-NLP/gte-Qwen2-7B-instruct`** (2024, mean-pool) | **+0.598** |
| `Qwen/Qwen3-Embedding-4B` (2025, EOS-pool) | +0.37 |
| `Qwen/Qwen3-Embedding-8B` (2025, EOS-pool) | +0.34 |
| `Qwen/Qwen3-Embedding-0.6B` (2025) | +0.29 |
| `sentence-transformers/all-mpnet-base-v2` (2021) | +0.24 |
| `Qwen/Qwen2.5-Math-7B-Instruct` (LLM hidden states, EOS-pool) | +0.12 |
| `Snowflake/snowflake-arctic-embed-l-v2.0` (2024-12) | +0.06 |
| `BAAI/bge-multilingual-gemma2` (Gemma2 9B, EOS-pool) | +0.04 |
| `intfloat/e5-mistral-7b-instruct` | −0.03 |

**Why gte-Qwen2-7B wins.** Mean pooling over the full problem preserves length- and structure-related signal that EOS-pool models (Qwen3-Embedding, e5-mistral) collapse into a single token. Qwen2's math-heavy pretraining gives the right inductive bias for olympiad text. Smaller MPNet-class models lack capacity; math-specialized LLMs (Qwen2.5-Math) cluster by topic rather than difficulty; ensembles of embedders degraded rather than helped.

---

## 6. Benchmarking Setup and Results

### 6.1 Setup

All benchmarks are run on the AIME 2026 dataset (30 problems). To eliminate variance from live API calls, all LLM responses (both models, all 7 nodes per problem, all filter combinations) are pre-computed once and stored in `build_dataset/save_all_*.json` files. Benchmark scripts load this data and evaluate routing policies deterministically.

In the end, the weak model was decided to be gpt oss 20B and the strong model was decided to be Gemini 3 Flash low. Those models were chosen for their relatively low pricing and the significant cost and performance gaps between them. This way, model selection could have massive benefits that benchmarks would reveal.

Results are saved as JSON files under `benchmark/`. Two quantities are reported per method, averaged over all 30 problems:
- **Accuracy (P)**: fraction of problems solved correctly.
- **Cost**: average API cost per node across all problems.

### 6.2 Evaluation methodology

Rather than comparing methods at a single operating point, each method is evaluated by sweeping its cost-weight hyperparameter `w_c` across a range of values. This produces a quality cost tradeoff curve in accuracy-vs-cost space for each method. A method is considered better if its curve lies above and to the left of a competitor's — that is, it achieves higher accuracy at the same cost, or lower cost at the same accuracy. This framing is important because no single `w_c` value is universally optimal: the right operating point depends on the allowed budget.

### 6.3 GenselectAgent benchmarks

Two groups of comparisons were run for GenselectAgent (4 generators, 3 filters):

**Group 1 — Multi-run comparison (averaged over 4 independent runs)**  
Methods compared by sweeping `w_c`:
- **Random**: uniform random model selection per node.
- **Difficulty (MySelector)**: uses pre-computed AIME difficulty scores to decide the number of strong-model generators; the remaining nodes use the GBR policy.
- **Difficulty with good/bad filter**: ablations testing whether the filter node's model choice significantly affects results.
- **Difficulty with combination (generator method/filter method)**: Uses different methods for generation and filtering.
- **EvoRoute**: Bayesian Thompson-sampling selector with semantic knowledge base.

![alt text](image-14.png)

### Using true difficulty

![alt text](image-13.png)

We can see however that there is still room for improvement. The grey points here are predicted when using actual difficulty instead of predicted difficulty. This shows that with better difficulty prediction (or other methods), one can achieve better performance.

**Group 2 — Single-run MySelector variants**  
Finer-grained comparison isolating the contribution of different components:
- Random baseline
- Logistic, gradient boosting, and XGBoost variants for the filter selector
- EvoRoute as reference

![alt text](image-12.png)

### 6.4 DMVAgent benchmarks

DMV stopping criteria were benchmarked in two variants (original and 25-feature knowledge base):
- **Fixed stopping**: terminate after a fixed number of generators (varying which).
- **n+1**: Use maximum agreement / (num_generators+1) as decision threshold.
- **Logistic regression stopping**: predict stop/continue from vote ratio and cost.
- **Gradient boosting stopping**: same features, GBR instead of logistic.
- **XGBoost stopping**: same features, XGBoost.

Results are sensitive to `w_c`: too low a cost weight over-spends on uncertain majorities; too high causes premature stopping before a correct majority is reached. The GBR and XGBoost stopping criteria trace better Pareto curves than fixed stopping across most cost levels.

<img src="image-4.png" width="48%">
<img src="image-5.png" width="48%">
(train/test on AIME 26) / (train on AIME 25, test on AIME 26)

### Other benchmarks

![alt text](image-6.png)
(Number of good generators vs accuracy)

We can see here that the number of generators using the strong model has a big impact on accuracy

### Difficulty estimation

<img src="image.png" width="48%">
<img src="image-1.png" width="48%">

(Estimated difficulty on x-axis vs avg@16 single-model accuracy on y-axis. Weak model on the left and strong model on the right. The blue linear regression is for the weaker model and the orange one for the strong model)

We can see here that the estimated difficulty has some correlation with the actual solve rate of the models, even though the difficulty estimator was trained on a different dataset.


<img src="image-9.png" width="48%">
<img src="image-10.png" width="48%">

(Estimated difficulty on x-axis vs P[filter selected correctly | exactly one child generated the correct answer]. On the left is the weak model and on the right the strong model)

We can actually see here, that estimated difficulty also has some correlation with filter accuracy. Notice also that the gap between weak and strong filter is a lot smaller than the gap between weak and strong generator.

### Difficulty-cost correlation

![alt text](image-11.png)

(x-axis shows the difficulty estimation and y-axis the cost of generation)

We can see here that difficulty doesn't have a meaningful correlation with generation cost.

---

## 7. Infrastructure and Tooling

Beyond the core routing logic, the following infrastructure was built:

- **Dataset builder** (`build_dataset.py`, `build_all_dataset.py`): pre-computes all LLM responses for a fixed dataset, enabling fast offline benchmarking. An important lesson during development was ensuring that the saved response corresponds to the actual model output, not an intermediate prompt — an early bug caused the filter output to be the generator prompt rather than the model's selection.
- **Visualization module** (`web/`): renders the DAG structure of an agent run using checkpoints, showing node outputs, model assignments, and costs.
- **Knowledge base persistence**: KB entries are serialized to JSON (`knowledge_base/`) between runs, allowing the routing policy to warm up from prior experience.

---

## 8. Current Status and Next Steps

The project has completed the following phases:
- Design and implementation of the graph execution framework.
- Implementation of three agent architectures (SimpleAgent, GenselectAgent, DMVAgent) and four routing strategies (GenselectSelector, EvoRoute, GeneticSelector, MySelector).
- Extensive benchmarking infrastructure enabling cost-free hyperparameter sweeps.
- A difficulty estimation model as an additional routing feature.
- Initial results showing MySelector tracing a better accuracy-vs-cost Pareto curve than EvoRoute across multiple `w_c` settings.

Immediate next steps are:
1. **Improve MySelector's cost efficiency**: the current Pareto curve shows good accuracy at higher cost levels; the goal is to push the curve leftward by improving the gradient-boosted quality predictor and tuning `w_c`. (I don't understand how EvoRoute can even be better)
2. **DMV with different models**: Use multiple models in addition to early stopping to further improve performance.
3. **Cross-dataset generalization**: some experiments use only AIME 2026 for both training and testing; training on AIME 2024 and 2025 (already available in the KB warm-up scripts) will reveal whether learned routing generalizes across problem sets.
4. **Ablation studies**: quantify the contribution of each feature to MySelector (percentage agreement vs. difficulty score vs. ancestor cost/model features) to build a cleaner understanding of what signals drive routing quality.
