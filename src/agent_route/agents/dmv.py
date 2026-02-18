import copy
from typing import Any, override

import regex
import yaml
from loguru import logger

from agent_route.api_client import APIClient
from agent_route.agents import BaseAgent, SolverResponse, Graph, Generator, Filter
import numpy as np
from agent_route.agents.select_models import *
from agent_route.agents.dmv_components import *

class DMVAgent(Graph):

    SELECTOR_CLASSES = {"genselect": GenselectSelector, "evoselect": EvoSelector, "random": RandomSelector, "none": NoneSelector}

    def __init__(self, batch_idx, problem_idx, run_idx, solver_config, **kwargs):
        super().__init__(batch_idx,problem_idx,run_idx,solver_config)
        self.model_config = solver_config["model_config"]["models"]
        self.scaffold_config = solver_config["scaffold_config"]
        self.num_generators = self.scaffold_config["num_generators"]
        self.max_workers = self.scaffold_config["max_concurrent_calls"]
        model_list = [yaml.safe_load(open(self.model_config[i], 'r')) for i in range(len(self.model_config))]
        
        self.client_names = []
        self.clients = []
        self.name_client = dict()
        for config in model_list:
            tmp = APIClient(**(copy.deepcopy(config)))
            self.clients.append(tmp)
            self.client_names.append(config["human_readable_id"])
            self.name_client[config["human_readable_id"]] = tmp
        gens_config = self.scaffold_config["generator"]["selector"]
        deci_config = self.scaffold_config["decision"]["selector"]
        stop_config = self.scaffold_config["stop"]["selector"]

        self.kb = kwargs.get("kb")
        self.kblock = kwargs.get("kblock")
        self.count_models = dict()
        for name in self.client_names:
            self.count_models[name] = 0
        print(self.kblock)
        self.generator_selector = DMVAgent.SELECTOR_CLASSES[gens_config["name"]](self.client_names)
        self.decision_selector = DMVAgent.SELECTOR_CLASSES[deci_config["name"]](self.client_names)
        self.stop_selector = DMVAgent.SELECTOR_CLASSES[stop_config["name"]](self.client_names)
        self.fail = 0
        # if ('answer' in kwargs):
        #     self.answer = int(kwargs.get("answer"))

        self.RUN_ID = "DMV"

        set_prompts(self.scaffold_config)

    @override
    def solve(self, stmt: str) -> SolverResponse:     
        self.problem_statement = stmt

        self._start_run(stmt)

        for i in range(self.num_generators):
            self.add_node(Generator(i*3,self.generator_selector))

        for i in range(self.num_generators):
            self.add_node(Decision(i*3+1,self.decision_selector))

        for i in range(self.num_generators):
            self.add_node(Stop(i*3+2,self.stop_selector))
        
        for i in range(self.num_generators):
            self.add_edge(i*3, i*3+1)
            self.add_edge(i*3+1, i*3+2)
            if (i != self.num_generators - 1):
                self.add_edge(i*3+1, i*3+3)
        self.end_node = self.num_generators*3-1
        end_node = self.execute()

        if end_node.output is None:
            result = "No solution found"
        else:
            result = end_node.output
        return self._end_run(str(result))