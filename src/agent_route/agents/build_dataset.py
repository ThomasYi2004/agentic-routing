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
        llmjudge_config = self.scaffold_config["llmjudgeequal"]["selector"]
        
        self.num_solves = self.scaffold_config["num_solves"]
        self.comparison_size = self.scaffold_config["comparison_size"]

        self.kb = kwargs.get("kb")

        self.count_models = dict()
        for name in self.client_names:
            self.count_models[name] = 0
        self.selector = BuildDataset.SELECTOR_CLASSES[gens_config["name"]](self.client_names)
        self.filter_selector = BuildDataset.SELECTOR_CLASSES[fils_config["name"]]
        self.stop_selector = BuildDataset.SELECTOR_CLASSES[stop_config["name"]](self.client_names)
        self.llmjudge_selector = BuildDataset.SELECTOR_CLASSES[llmjudge_config["name"]](self.client_names, 0)
        self.generator_selector = self.selector
        self.fail = 0
        if ('answer' in kwargs):
            self.answer = kwargs.get("answer")
        self.llmjudge = True

        # self.RUN_ID = "dataset"
        # self.generator_selector.add_entry(KBEntry(Generator, self.client_names[0],"hi", [1,1], None, 100, 100, 1, 1))
        # self.generator_selector.add_entry(KBEntry(Generator, self.client_names[1],"hello", [1,1], None, 30, 150, 1, 1))

        set_prompts(self.scaffold_config)

    @override
    def solve(self, stmt: str) -> SolverResponse:     
        self.problem_statement = stmt
        

        self._start_run(stmt)
        num_nodes = 3*24*2
        self.end_node = num_nodes
        choices = [[0,4],[1,5],[2,6],[3,7]]
        counter = 0
        self.add_node(Stop(num_nodes,self.stop_selector))
        for i1 in range(3):
            for i2 in range(i1+1, 4):
                gen1=i1
                gen2=i2
                self.add_node(Generator(counter, self.generator_selector, self.kb,gen1,self.llmjudge))
                counter += 1
                self.add_node(Generator(counter, self.generator_selector, self.kb,gen2, self.llmjudge))
                counter += 1
                self.add_node(LLMJudgeEqual(counter, self.llmjudge_selector))
                self.add_edge(counter-2, counter)
                self.add_edge(counter-1, counter)
                self.add_edge(counter, num_nodes)
                counter += 1
                # for j1 in range(2):
                #     for j2 in range(2):
                #         # for k in range(2):
                #         gen1 = choices[i1][j1]
                #         gen2 = choices[i2][j2]
                #         self.add_node(Generator(counter, self.generator_selector, self.kb,gen1,self.llmjudge))
                #         counter += 1
                #         self.add_node(Generator(counter, self.generator_selector, self.kb,gen2, self.llmjudge))
                #         counter += 1
                #         self.add_node(LLMJudgeEqual(counter, self.llmjudge_selector))
                #         self.add_edge(counter-2, counter)
                #         self.add_edge(counter-1, counter)
                #         self.add_edge(counter, num_nodes)
                #         counter += 1

        end_node = self.execute()
        counter = 2
        results = []
        equal_answers = []
        for i1 in range(3):
            for i2 in range(i1+1, 4):
                # for j1 in range(2):
                #     for j2 in range(2):
                        # for k in range(2):
                        # gen1 = choices[i1][j1]
                        # gen2 = choices[i2][j2]
                        # ind = 64*k+8*gen1+gen2
                if (self.nodes[counter].output == "yes"):
                    equal_answers.append((self.nodes[counter-2].output,self.nodes[counter-1].output))
                else:
                    print("NO")
                # results.append({"index": ind, "text": self.nodes[counter].text, "output":self.nodes[counter].output, "cost": self.nodes[counter].cost})
                counter += 3

        if not end_node.output:
            end_node.output = "No result"
        return self._end_run(end_node.output,answers=results, equal_answers=equal_answers)