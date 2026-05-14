"""This module defines the base Agent class for solving math problems."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override

from agent_route.agents.build_dataset import BuildDataset
from agent_route.agents.run_single_llm import SingleLLM
from loguru import logger
from tqdm import tqdm

from agent_route.agents import BaseSolver, SelfcheckAgent, EulerAgent, MathAgent, StaticMathAgent, DeepSeekMathAgent, SimpleAgent, GenselectAgent, DMVAgent,GeneticAgent, BuildDataset


class AgentPool(BaseSolver):
    """
    A solver that manages a pool of agents to solve problems.
    """

    AGENT_CLASSES = {"selfcheck": SelfcheckAgent, 
                     "math_agent": MathAgent, "static_math_agent": StaticMathAgent, 
                     "deepseek_agent": DeepSeekMathAgent, "euler": EulerAgent,
                     "simple_agent": SimpleAgent, "genselect_agent": GenselectAgent,
                     "dmv_agent": DMVAgent, "genetic_agent": GeneticAgent,
                     "singlellm": SingleLLM, "build_dataset": BuildDataset
                     }  # Add other agent classes as needed

    def __init__(self, solver_config):
        super().__init__(solver_config)

        # AgentPool handles multithreading, individual agents use
        # model_config["concurrent_requests"] internally, but usually send 1 query at a time to APIClient.
        self.scaffold_config = self.solver_config["scaffold_config"]
        self.n_threads = self.scaffold_config.get("n_threads", 1)
        self.AGENT_CLASS = AgentPool.AGENT_CLASSES[self.scaffold_config["scaffold_name"]]
        self.kb = []
        self.kblock = threading.Lock()
        self.count_models = dict()

    def _run_agent(self, batch_idx: int, problem_idx: int, run_idx: int, stmt: str, answer: str = None):
        agent = self.AGENT_CLASS(
            batch_idx=batch_idx,
            problem_idx=problem_idx,
            run_idx=run_idx,
            solver_config=self.solver_config,
            kb=self.kb,
            kblock=self.kblock,
            answer=answer,
            count_models = self.count_models,
            w_c = self.w_c,
            dataset = self.dataset
            )
        return agent.solve(stmt)

    @override
    def solve_batch(self, stmt_batch: list[tuple[str, Any]], batch_idx_to_problem_idx: dict[int, int], batch_idx_to_run_idx: dict[int, int], kb=[],w_c=None,dataset=None):
        """
        Solves a batch of problems. Handles multithreading, launching one Agent per problem.

        Args:
            stmt_batch (list[tuple[str, Any]]): A batch of problem statements as (text, image) pairs.
            batch_idx_to_problem_idx (dict[int, int]): A mapping from batch indices to original problem indices.
            batch_idx_to_run_idx (dict[int, int]): A mapping from batch indices to run indices.

        Yields:
            solver_response: A SolverResponse object containing the batch_index, the conversation array, detailed cost, and history for each problem.
        """

        self.kb = kb
        self.w_c = w_c
        self.dataset = dataset
        logger.info(f"Starting agents with n_threads={self.n_threads} for batch of size {len(stmt_batch)}.")
        with ThreadPoolExecutor(max_workers=self.n_threads) as executor:
            futures = []
            for batch_idx, stmt in enumerate(stmt_batch):
                problem_idx = batch_idx_to_problem_idx[batch_idx]
                run_idx = batch_idx_to_run_idx[batch_idx]
                if ('answer' in stmt):
                    futures.append(executor.submit(self._run_agent, batch_idx, problem_idx, run_idx, stmt['problem'], answer=stmt['answer']))
                elif ("Short Answer" in stmt):
                    print("hi", stmt['Problem'])
                    futures.append(executor.submit(self._run_agent, batch_idx, problem_idx, run_idx, stmt['Problem'], answer=stmt['Short Answer']))
                else:
                    futures.append(executor.submit(self._run_agent, batch_idx, problem_idx, run_idx, stmt))
            iterator = as_completed(futures)
            iterator = tqdm(iterator, total=len(futures))
            for future in iterator:
                solver_response = future.result()
                logger.info(f"[{solver_response.idx}] Agent completed solving problem.")
                yield solver_response