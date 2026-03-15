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
from agent_route.agents.genselect_components import set_prompts
from agent_route.agents.build_dataset_components import *
from agent_route.agents.select_models import *

class BuildDataset(Graph):

    SELECTOR_CLASSES = {"genselect": GenselectSelector, "evoselect": EvoSelector, "myselect": MySelector, "manual": ManualSelector, "none": NoneSelector, "bitwise": BitwiseSelector}

    def __init__(self, batch_idx, problem_idx, run_idx, solver_config, **kwargs):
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
        fils_config = self.scaffold_config["filter"]["selector"]
        stop_config = self.scaffold_config["stop"]["selector"]
        
        self.num_solves = self.scaffold_config["num_solves"]
        self.comparison_size = self.scaffold_config["comparison_size"]

        self.kb = kwargs.get("kb")

        self.count_models = dict()
        for name in self.client_names:
            self.count_models[name] = 0
        self.selector = BuildDataset.SELECTOR_CLASSES[gens_config["name"]](self.client_names)
        self.filter_selector = BuildDataset.SELECTOR_CLASSES[fils_config["name"]]
        self.stop_selector = BuildDataset.SELECTOR_CLASSES[stop_config["name"]](self.client_names)
        self.generator_selector = self.selector
        self.fail = 0
        if ('answer' in kwargs):
            self.answer = int(kwargs.get("answer"))

        self.RUN_ID = "dataset"
        # self.generator_selector.add_entry(KBEntry(Generator, self.client_names[0],"hi", [1,1], None, 100, 100, 1, 1))
        # self.generator_selector.add_entry(KBEntry(Generator, self.client_names[1],"hello", [1,1], None, 30, 150, 1, 1))

        set_prompts(self.scaffold_config)

    @override
    def solve(self, stmt: str) -> SolverResponse:     
        self.problem_statement = stmt
        def num_filter_nodes():
            sum = 1
            cur = 1
            while (cur * self.comparison_size < self.num_solves):
                cur *= self.comparison_size
                sum += cur
            return sum
        

        self._start_run(stmt)
        num_nodes = self.num_solves+num_filter_nodes()

        for j in range(128):
            for i in range(self.num_solves):
                self.add_node(Generator(i+j*num_nodes,self.generator_selector, self.kb, j))

            for i in range(num_filter_nodes()):
                self.add_node(Filter(i+self.num_solves+j*num_nodes,self.filter_selector(self.client_names, j)))

            cur = self.num_solves
            cur_ind = 0
            while (cur > 1):
                for i in range(cur):
                    self.add_edge(cur_ind+i+j*num_nodes, cur_ind+cur+i//self.comparison_size+j*num_nodes)

                cur_ind += cur
                cur //= self.comparison_size

        self.add_node(Stop(128*7, self.stop_selector))
        for i in range(6,128*7, 7):
            self.add_edge(i,128*7)
        self.end_node = 128*7

        end_node = self.execute()
        results = [[self.nodes[i+j*7].output for i in range(7)] for j in range(128)]
        costs = [[self.nodes[i+j*7].cost for i in range(7)] for j in range(128)]
        return self._end_run(end_node.output,answers=results,costs=costs)