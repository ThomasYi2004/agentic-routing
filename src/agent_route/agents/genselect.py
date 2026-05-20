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

class GenselectAgent(Graph):

    SELECTOR_CLASSES = {"genselect": GenselectSelector, "evoselect": EvoSelector, "myselect": MySelector, "manual": ManualSelector}

    def __init__(self, batch_idx, problem_idx, run_idx, solver_config, **kwargs):
        self.dataset = kwargs.get("dataset")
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
        llmjudge_config = self.scaffold_config["llmjudge"]["selector"]
        w_c = kwargs.get("w_c")
        self.kb = kwargs.get("kb")
        self.kblock = kwargs.get("kblock")
        self.count_models = dict()
        for name in self.client_names:
            self.count_models[name] = 0
        print(self.kblock)
        self.selector = GenselectAgent.SELECTOR_CLASSES[gens_config["name"]](self.client_names, gens_config["threshold"], kb=self.kb, kblock=self.kblock, w_p=gens_config["w_p"], w_c=w_c, w_d=gens_config["w_d"], count_models=self.count_models,problem_idx=self.problem_idx)
        self.generator_selector = self.selector
        self.filter_selector = self.selector
        self.llmjudge_selector = GenselectAgent.SELECTOR_CLASSES[llmjudge_config["name"]](self.client_names, 0)
        self.fail = 0
        self.llmjudge = True
        if ('answer' in kwargs):
            if (self.llmjudge):
                self.answer = kwargs.get("answer")
            else:
                self.answer = int(kwargs.get("answer"))
            self.shortanswer = kwargs.get("answer")

        # self.RUN_ID = "test_id"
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
        for i in range(self.num_solves):
            self.add_node(Generator(i,self.generator_selector, self.llmjudge))

        for i in range(num_filter_nodes()):
            self.add_node(Filter(i+self.num_solves,self.filter_selector))
        

        self.end_node = self.num_solves+num_filter_nodes()-1

        cur = self.num_solves
        cur_ind = 0
        while (cur > 1):
            for i in range(cur):
                self.add_edge(cur_ind+i, cur_ind+cur+i//self.comparison_size)

            cur_ind += cur
            cur //= self.comparison_size

        
        if (self.llmjudge):
            self.add_node(LLMJudge(self.end_node+1, self.llmjudge_selector, self.answer))
            self.add_edge(self.end_node,self.end_node+1)
            self.end_node = self.end_node+1
        end_node = self.execute()
        node_outputs = [o.output for o in self.nodes.values() if o.id < 4]
        if end_node.output is None:
            result = "No solution found"
            P = 0
            self.correct_solve = False
            for entry in self.selector.tmp_entry:
                entry.P = P
            # self.selector.add_entries(self.selector.tmp_entry)
            self.fail = 1
            return self._end_run(result, tmp_kb=self.selector.tmp_entry, correct_solve=self.correct_solve, fail=self.fail, count_models=self.count_models, node_outputs=node_outputs)
        # result = end_node.output.splitlines()
        # tmp = result.split("FINAL ANSWER:")
        # if (len(tmp) < 2):
        #     print("Final answer parsing error, got: ", result)
        #     result = "No solution found"
        #     P = 0
        #     self.correct_solve = False
        #     self.fail = 1
        # else:
            # result = result.split("FINAL ANSWER:")[1].strip()

        if (self.llmjudge):
            if (end_node.output == "yes"):
                P=1
                self.correct_solve = True
            elif (end_node.output == "no"):
                P=0
                self.correct_solve = False
            else:
                P = 0
                self.correct_solve = False
                print("LLM Judge failed", end_node.output)
        else:
            result = parse_result(end_node.output)
            result = re.search(r"\d+", result)
            try:
                if (result):
                    result = int(result.group())
                    final = result
                # print("Final Answer: ", final)
                # print("Correct Answer: ", self.answer)
                    if (final == self.answer):
                        P = 1
                        self.correct_solve = True
                    else:
                        P = 0
                        self.correct_solve = False
                else:
                    P = 0
                    self.correct_solve = False
            except ValueError:
                print("Final answer parsing error, got: ", result)
                P = 0
                self.correct_solve = False
                self.fail = 1
                result = "Parsing error"
        for entry in self.selector.tmp_entry:
            entry.P = P
        # self.selector.add_entries(self.selector.tmp_entry)
        return self._end_run(end_node.output, tmp_kb=self.selector.tmp_entry, correct_solve=self.correct_solve, fail=self.fail, count_models=self.count_models, node_outputs=node_outputs)
        




        # def generate_solution():
        #     prompt = self.generation_prompt.format(
        #         problem = stmt
        #     )
        #     convo = [{"role": "user", "content": prompt}]
        #     convo = self._query(self.simple_client, convo)
        #     return convo[-1]["content"]
        
        # def filter_solution(proofs):
        #     sols = ""
        #     for i in range(len(proofs)):
        #         sols += "Proof " + str(i) + "\n"
        #         sols += proofs[i] + "\n"
        #         sols += "\n"
            
        #     prompt = self.verification_prompt.format(
        #         problem = stmt,
        #         solutions = sols
        #     )

        #     convo = [{"role": "user", "content": prompt}]
        #     convo = self._query(self.simple_client, convo)
        #     ind = convo[-1]["content"]

        #     if (ind.isdigit()):
        #         return int(ind)
        #     else:
        #         print("index error", ind)
        #         return 0
        
        # def score_solution(proof):
        #     prompt = self.score_prompt.format(
        #         problem = stmt,
        #         solution = proof
        #     )

        #     convo = [{"role": "user", "content": prompt}]
        #     convo = self._query(self.simple_client, convo)
        #     output = convo[-1]["content"]

        #     def is_finite_float(s):
        #         import math
        #         try:
        #             x = float(s)
        #             return math.isfinite(x)
        #         except ValueError:
        #             return False
                

        #     if (is_finite_float(output)):
        #         return float(output)
        #     else:
        #         print("scoring error")
        #         return 0
            

        # solves = []
        # with ThreadPoolExecutor(max_workers=self.num_solves) as executor:
        #         futures = [executor.submit(generate_solution) for _ in range(self.num_solves)]
        #         for future in as_completed(futures):
        #             solves.append(future.result())

        # best_solves = solves
        # while (len(best_solves) > 1):
        #     tmp = []
        #     num_best_solves = len(best_solves) // self.comparison_size
        #     with ThreadPoolExecutor(max_workers=num_best_solves) as executor:
        #         futures = [executor.submit(filter_solution, best_solves[i*self.comparison_size : (i+1)*self.comparison_size]) for i in range(num_best_solves)]
        #         for future in as_completed(futures):
        #             tmp.append(future.result())
            
        #     filtered_solves = []
        #     for i in range(len(tmp)):
        #         if (0 <= tmp[i] and tmp[i] < self.comparison_size):
        #             ind = tmp[i]
        #         else:
        #             ind = 0
        #         print(ind)
        #         filtered_solves.append(best_solves[i*self.comparison_size : (i+1)*self.comparison_size][ind])
            
        #     best_solves = filtered_solves.copy()

        # score_best = score_solution(best_solves[0])
        # score_baseline = score_solution(generate_solution())
        # print("Best Score: ", score_best, "Baseline Score:", score_baseline)
        # return self._end_run(best_solves[0])