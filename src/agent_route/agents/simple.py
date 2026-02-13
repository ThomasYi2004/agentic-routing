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

class SimpleAgent(BaseAgent):


    def __init__(self, batch_idx, problem_idx, run_idx, solver_config):
        super().__init__(batch_idx,problem_idx,run_idx,solver_config)
        self.model_config = solver_config["model_config"]
        self.scaffold_config = solver_config["scaffold_config"]
        args = copy.deepcopy(self.model_config)
        self.simple_client = APIClient(**args)
        self.RUN_ID = "test_id"

    @override
    def solve(self, stmt: str) -> SolverResponse:
        prompt = "Solve this problem: " + stmt
        convo = [{"role": "user", "content": prompt}]
        self._start_run(stmt)
        s = self._query(self.simple_client, convo)
        return self._end_run(s)