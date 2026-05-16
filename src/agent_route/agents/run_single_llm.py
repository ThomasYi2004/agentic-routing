import copy
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override
from hashlib import md5

import regex
import yaml
from loguru import logger

from agent_route.api_client import APIClient
from agent_route.agents import BaseAgent, SolverResponse, Graph, Generator, Filter
import numpy as np
from agent_route.agents.genselect_components import *
from agent_route.agents.select_models import *

class SingleLLM(Graph):

    SELECTOR_CLASSES = {"genselect": GenselectSelector, "evoselect": EvoSelector, "myselect": MySelector, "manual": ManualSelector, "none": NoneSelector}

    def __init__(self, batch_idx, problem_idx, run_idx, solver_config, **kwargs):
        self.dataset=kwargs.get("dataset")
        super().__init__(batch_idx,problem_idx,run_idx,solver_config)
        self.model_config = solver_config["model_config"]["models"]
        self.scaffold_config = solver_config["scaffold_config"]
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
        stop_config = self.scaffold_config["stop"]["selector"]
        llmjudge_config = self.scaffold_config["llmjudge"]["selector"]
        self.count_models = dict()
        for name in self.client_names:
            self.count_models[name] = 0
        self.selector = SingleLLM.SELECTOR_CLASSES[gens_config["name"]]
        self.stop_selector = SingleLLM.SELECTOR_CLASSES[stop_config["name"]](self.client_names)
        self.generator_selector = self.selector
        self.fail = 0
        self.llmjudge_selector = SingleLLM.SELECTOR_CLASSES[llmjudge_config["name"]](self.client_names, 0)
        self.answer = kwargs.get("answer")
        # self.RUN_ID = "test_id"
        # self.generator_selector.add_entry(KBEntry(Generator, self.client_names[0],"hi", [1,1], None, 100, 100, 1, 1))
        # self.generator_selector.add_entry(KBEntry(Generator, self.client_names[1],"hello", [1,1], None, 30, 150, 1, 1))

        set_prompts_generator(self.scaffold_config)

    @override
    def solve(self, stmt: str) -> SolverResponse:     
        self.problem_statement = stmt

        self._start_run(stmt)
        for i in range(8):
            self.add_node(Generator(i,self.generator_selector(self.client_names, i//4), True))
        for i in range(8,16):
            self.add_node(LLMJudge(i,self.llmjudge_selector,self.answer))
        self.add_node(Stop(16, self.stop_selector))

        for i in range(8):
            self.add_edge(i,8+i)
            self.add_edge(8+i,16)
        
        self.end_node = 16

            
        end_node = self.execute()
        # results = [self.nodes[i].output for i in range(8)]
        costs = [self.nodes[i].cost for i in range(8,16)]
        results = [self.nodes[i].output for i in range(8) if self.nodes[i+8].output == "yes"]
        return self._end_run(self.nodes[0].output,answers=results,costs=costs)
