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

class GeneticAgent(Graph):

    SELECTOR_CLASSES = {"genselect": GenselectSelector, "evoselect": EvoSelector, "genetic": GeneticSelector}

    def __init__(self, batch_idx, problem_idx, run_idx, solver_config, **kwargs):
        super().__init__(batch_idx,problem_idx,run_idx,solver_config)
        self.model_config = solver_config["model_config"]["models"]
        self.scaffold_config = solver_config["scaffold_config"]
        self.num_solves = self.scaffold_config["num_solves"]
        self.comparison_size = self.scaffold_config["comparison_size"]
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

        self.kb = kwargs.get("kb")
        self.kblock = kwargs.get("kblock")
        self.count_models = dict()
        for name in self.client_names:
            self.count_models[name] = 0
        print(self.kblock)
        self.selector = GeneticAgent.SELECTOR_CLASSES[gens_config["name"]](self.client_names, gens_config["threshold"], kb=self.kb, kblock=self.kblock, w_p=gens_config["w_p"], w_c=gens_config["w_c"], w_q=gens_config["w_q"])
        self.fail = 0
        if ('answer' in kwargs):
            self.answer = int(kwargs.get("answer"))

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
        
        self.selector.prepare(stmt, 7)

        self._start_run(stmt)

        for i in range(self.num_solves):
            self.add_node(Generator(i,self.selector))

        for i in range(num_filter_nodes()):
            self.add_node(Filter(i+self.num_solves,self.selector))
        
        self.end_node = self.num_solves+num_filter_nodes()-1

        cur = self.num_solves
        cur_ind = 0
        while (cur > 1):
            for i in range(cur):
                self.add_edge(cur_ind+i, cur_ind+cur+i//self.comparison_size)

            cur_ind += cur
            cur //= self.comparison_size

            
        end_node = self.execute()
        if end_node.output is None:
            result = "No solution found"
            P = 0
            self.correct_solve = False
            entry = Genom(g=self.selector.genome, q=stmt, e=self.selector.embedded_query, diff=self.selector.query_difficulty, c=self.detailed_cost["cost"], P=P)
            self.selector.add_entries([entry])
            self.fail = 1
            return self._end_run(result, entry=entry, correct_solve=self.correct_solve, fail=self.fail)
        result = end_node.output.splitlines()[-1]
        tmp = result.split("FINAL ANSWER:")
        if (len(tmp) < 2):
            print("Final answer parsing error, got: ", result)
            result = "No solution found"
            P = 0
            self.correct_solve = False
            self.fail = 1
        else:
            result = result.split("FINAL ANSWER:")[1].strip()
            try:
                final = int(result)
                # print("Final Answer: ", final)
                # print("Correct Answer: ", self.answer)
                if (final == self.answer):
                    P = 1
                    self.correct_solve = True
                else:
                    P = 0
                    self.correct_solve = False
            except ValueError:
                print("Final answer parsing error, got: ", result)
                P = 0
                self.correct_solve = False
                self.fail = 1
        entry = Genom(g=self.selector.genome, q=stmt, e=self.selector.embedded_query, diff=self.selector.query_difficulty, c=self.detailed_cost["cost"], P=P)
        self.selector.add_entries([entry])
        return self._end_run(result, entry=entry, correct_solve=self.correct_solve, fail=self.fail)