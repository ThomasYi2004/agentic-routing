import copy
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override
from hashlib import md5

import regex
from loguru import logger

from agent_route.api_client import APIClient
from agent_route.agents import BaseAgent, SolverResponse
import numpy as np

class GenselectAgent(BaseAgent):


    def __init__(self, batch_idx, problem_idx, run_idx, solver_config):
        super().__init__(batch_idx,problem_idx,run_idx,solver_config)
        self.model_config = solver_config["model_config"]
        self.scaffold_config = solver_config["scaffold_config"]
        self.num_solves = self.scaffold_config["num_solves"]
        self.comparison_size = self.scaffold_config["comparison_size"]
        self.generation_prompt = self.scaffold_config["generation_prompt"]
        self.verification_prompt = self.scaffold_config["verification_prompt"]
        self.score_prompt = self.scaffold_config["score_prompt"]
        args = copy.deepcopy(self.model_config)
        self.simple_client = APIClient(**args)
        self.RUN_ID = "test_id"

    @override
    def solve(self, stmt: str) -> SolverResponse:
        def generate_solution():
            prompt = self.generation_prompt.format(
                problem = stmt
            )
            convo = [{"role": "user", "content": prompt}]
            convo = self._query(self.simple_client, convo)
            return convo[-1]["content"]
        
        def filter_solution(proofs):
            sols = ""
            for i in range(len(proofs)):
                sols += "Proof " + str(i) + "\n"
                sols += proofs[i] + "\n"
                sols += "\n"
            
            prompt = self.verification_prompt.format(
                problem = stmt,
                solutions = sols
            )

            convo = [{"role": "user", "content": prompt}]
            convo = self._query(self.simple_client, convo)
            ind = convo[-1]["content"]

            if (ind.isdigit()):
                return int(ind)
            else:
                print("index error", ind)
                return 0
        
        def score_solution(proof):
            prompt = self.score_prompt.format(
                problem = stmt,
                solution = proof
            )

            convo = [{"role": "user", "content": prompt}]
            convo = self._query(self.simple_client, convo)
            output = convo[-1]["content"]

            def is_finite_float(s):
                import math
                try:
                    x = float(s)
                    return math.isfinite(x)
                except ValueError:
                    return False
                

            if (is_finite_float(output)):
                return float(output)
            else:
                print("scoring error")
                return 0
            
             

        self._start_run(stmt)
        solves = []
        with ThreadPoolExecutor(max_workers=self.num_solves) as executor:
                futures = [executor.submit(generate_solution) for _ in range(self.num_solves)]
                for future in as_completed(futures):
                    solves.append(future.result())

        best_solves = solves
        while (len(best_solves) > 1):
            tmp = []
            num_best_solves = len(best_solves) // self.comparison_size
            with ThreadPoolExecutor(max_workers=num_best_solves) as executor:
                futures = [executor.submit(filter_solution, best_solves[i*self.comparison_size : (i+1)*self.comparison_size]) for i in range(num_best_solves)]
                for future in as_completed(futures):
                    tmp.append(future.result())
            
            filtered_solves = []
            for i in range(len(tmp)):
                if (0 <= tmp[i] and tmp[i] < self.comparison_size):
                    ind = tmp[i]
                else:
                    ind = 0
                print(ind)
                filtered_solves.append(best_solves[i*self.comparison_size : (i+1)*self.comparison_size][ind])
            
            best_solves = filtered_solves.copy()

        score_best = score_solution(best_solves[0])
        score_baseline = score_solution(generate_solution())
        print("Best Score: ", score_best, "Baseline Score:", score_baseline)
        return self._end_run(best_solves[0])