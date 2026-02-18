import copy
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override
from hashlib import md5

import regex
from loguru import logger

from agent_route.api_client import APIClient
from agent_route.agents import Node
import numpy as np
from scipy.stats import invgamma, norm
from sentence_transformers import SentenceTransformer

class Selector:
    
    def __init__(self, model_pool):
        self.model_pool = model_pool
        self.seed = np.random.default_rng(23)

    def choose_model(self, prompt, input_list, role):
        assert(False)

class GenselectSelector(Selector):
    
    def __init__(self, model_pool, threshold, **kwargs):
        super().__init__(model_pool)
        self.threshold = threshold

    def choose_model(self, query, input_list):
        prompt = query[-1]["content"]
        input_len = len(prompt) if prompt is not None else 0
        for elem in input_list:
            if (elem.output is not None):
                input_len += len(elem.output)

        if input_len <= self.threshold:
            return self.model_pool[0]
        else:
            return self.model_pool[1]
        
    def process_response(self,response_data, input_list, cost, duration):
        pass
        
class EvoSelector(Selector):
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    def __init__(self, model_pool, threshold, kb, kblock, w_p, w_c, w_d, count_models = dict()):
        super().__init__(model_pool)
        self.kb = kb
        self.kblock = kblock
        self.threshold = threshold
        self.w_p = w_p
        self.w_c = w_c
        self.w_d = w_d
        #temporary entries before adding to kb after full problem solve
        self.tmp_entry = []
        self.count_models = count_models

    def choose_model(self, query, input_list, role):

        # return random.choice(self.model_pool)
        # return self.model_pool[0] if random.random() < 0.5 else self.model_pool[1]

        def lt(l1,l2):
            return (stats[l1][0] <= stats[l2][0] and stats[l1][1] >= stats[l2][1] and stats[l1][2] >= stats[l2][2]
                    and (stats[l1][0] < stats[l2][0] or stats[l1][1] > stats[l2][1] or stats[l1][2] > stats[l2][2]))

        embed_query = self.embed(query)
        with self.kblock:
            K_agent = set(filter(lambda x: x.i == str(role), self.kb))
            K_sem = set(filter(lambda x: self.sim(embed_query, x.e) >= self.threshold, self.kb))

        K_tool = set([])
        K_cand = K_agent | K_sem | K_tool
        L_cand = set([r.l for r in K_cand])

        K = dict([])
        for l in L_cand:
            K[l] = list(filter(lambda x: x.l == l, K_cand))
        K_cand = K

        stats = dict([])
        for l in L_cand:
            length = len(K_cand[l])
            p = sum([r.P*r.sigma for r in K_cand[l]])/length
            c = sum([r.c for r in K_cand[l]])/length
            d = sum([r.d for r in K_cand[l]])/length
            stats[l] = (p,c,d)

        L_diff = set([])
        for l1 in L_cand:
            for l2 in L_cand:
                if (lt(l1,l2)):
                    L_diff.add(l1)
        L_pareto = L_cand - L_diff

        l_max = self.model_pool[0]
        U_max = -2e9
        for l in L_pareto:
            n = len(K_cand[l])
            print(l, n)
            if (n > 1):
                sp = max(sum([(r.P*r.sigma-stats[l][0])**2 for r in K_cand[l]])/(n-1),1e-5)
                sc = max(sum([(r.c-stats[l][1])**2 for r in K_cand[l]])/(n-1),1e-5)
                sd = max(sum([(r.d-stats[l][2])**2 for r in K_cand[l]])/(n-1),1e-5)
            else:
                sp = 1e-5
                sc = 1e-5
                sd = 1e-5
            v = [sp,sc,sd]
            print(v)
            mu = list(stats[l])
            alpha = [n/2 for i in range(3)]
            beta = [(n-1)*v[i]/2 for i in range(3)]
            # print(alpha,beta)
            var_sample = invgamma.rvs(a=alpha, scale=beta, random_state=self.seed)
            mu_sample = norm.rvs(loc=mu, scale=np.sqrt(var_sample / v), random_state=self.seed)
            x = norm.rvs(loc=mu_sample, scale=np.sqrt(var_sample), random_state=self.seed)

            U_l = self.w_p*x[0]-self.w_c*x[1]-self.w_d*x[2]
            if (U_l > U_max):
                U_max = U_l
                l_max = l

        print(U_max)
        if (l_max not in self.count_models):
            self.count_models[l_max] = 1
        else:
            self.count_models[l_max] += 1
        return l_max


    def embed(self, query):
        embedding = self.embed_model.encode(query, normalize_embeddings=True)
        # embedding = [1,1]
        return embedding.reshape(-1)

    def sim(self, e1,e2):
        A = np.array(e1)
        B = np.array(e2)
        return np.dot(A,B)/ (np.linalg.norm(A)*np.linalg.norm(B))
    
    def add_entries(self, entries):
        with self.kblock:
            self.kb.extend(entries)

    def add_tmp_entry(self, entry):
        self.tmp_entry.append(entry)

    def process_response(self,response_data, input_list, cost, duration, role, query, P, client):
        with self.kblock:
            self.add_tmp_entry(KBEntry(str(role), client, query[-1]["content"], self.embed(query).tolist(), None,cost, duration, 1, P))

class KBEntry:

    def __init__(self, i= None,l = None,q = None,e = None,T = None,c = None,d = None,sigma = None,P = None):
        self.i = i
        self.l = l
        self.q = q
        self.e = e
        self.T = T
        self.c = c
        self.d = d
        self.sigma = sigma
        self.P = P

    def __str__(self):
        return f"KBEntry(i={self.i}, l={self.l}, c={self.c}, d={self.d}, P={self.P})"
    
    def __repr__(self):
        return self.__str__()
    
class RandomSelector(Selector):

    def __init__(self, model_pool):
        super().__init__(model_pool)

    def choose_model(self, query, input_list, role):
        return random.choice(self.model_pool)
    
    def process_response(self,response_data, input_list, cost, duration, role, query, P, client):
        pass
    
class NoneSelector(Selector):
    def __init__(self, model_pool):
        super().__init__(model_pool)

    def choose_model(self, query, input_list, role):
        return None
    
    def process_response(self,response_data, input_list, cost, duration, role, query, P, client):
        pass