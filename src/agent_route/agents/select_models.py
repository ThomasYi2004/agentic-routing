import copy
import json
from pyexpat import model
from queue import Queue
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override
from hashlib import md5
import xgboost as xgb

import regex
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LinearRegression, LogisticRegression
from sklearn.preprocessing import OrdinalEncoder
from agent_route.agents.dmv_components import Decision, Stop
from agent_route.agents.genselect_components import parse_result
from loguru import logger

from agent_route.api_client import APIClient
from agent_route.agents import Node
import numpy as np
from scipy.stats import invgamma, norm
from sentence_transformers import SentenceTransformer
import threading

class Selector:
    
    def __init__(self, model_pool):
        self.model_pool = model_pool
        self.seed = np.random.default_rng(23)

    def choose_model(self, prompt, input_list, role, **kwargs):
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

    def __init__(self, model_pool, threshold, kb, kblock, w_p, w_c, w_d, count_models = dict(), **kwargs):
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
        self.problem_idx = kwargs.get("problem_idx")
        self.problem_stmt = kwargs.get("problem_statement")

    def choose_model(self, query, input_list, role, node_nr):

        # return random.choice(self.model_pool)
        # return self.model_pool[1] if random.random() < 0.5 else self.model_pool[0]

        def lt(l1,l2):
            return (stats[l1][0] <= stats[l2][0] and stats[l1][1] >= stats[l2][1] and stats[l1][2] >= stats[l2][2]
                    and (stats[l1][0] < stats[l2][0] or stats[l1][1] > stats[l2][1] or stats[l1][2] > stats[l2][2]))

        embed_query = self.embed(query)
        with self.kblock:
            K_agent = set(filter(lambda x: x.i == str(role), self.kb))
            K_sem = set(filter(lambda x: self.sim(embed_query, x.e) >= self.threshold, self.kb))

        # print(list(map(lambda x : self.sim(embed_query, x.e), self.kb)))
        K_tool = set([])
        K_cand = K_agent | K_sem | K_tool
        L_cand = set([r.l for r in K_cand])

        K = dict([])
        # print(len(self.kb))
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
            # print(stats[l])
        # assert stats['Gemini 3 Flash low'][0] > stats['gpt oss'][0], f"{stats["Gemini 3 Flash low"]} {stats['gpt oss']}"

        # print(stats["gpt oss"], stats["Gemini 3 Flash low"])
        L_diff = set([])
        for l1 in L_cand:
            for l2 in L_cand:
                if (lt(l1,l2)):
                    L_diff.add(l1)
        L_pareto = L_cand - L_diff
        # L_pareto = L_cand

        l_max = self.model_pool[0]
        U_max = -2e9
        mydict = dict()
        mydict2 = dict()
        mydict3 = dict()
        # assert len(L_pareto) > 1, L_pareto
        for l in L_pareto:
            # print(node_nr, (threading.get_ident()), self.w_c, self.problem_idx)
            n = len(K_cand[l])
            # print(l, n)
            if (n > 1):
                sp = max(sum([(r.P*r.sigma-stats[l][0])**2 for r in K_cand[l]])/(n-1),1e-9)
                sc = max(sum([(r.c-stats[l][1])**2 for r in K_cand[l]])/(n-1),1e-9)
                sd = max(sum([(r.d-stats[l][2])**2 for r in K_cand[l]])/(n-1),1e-9)
            else:
                sp = 1e-9
                sc = 1e-9
                sd = 1e-9
            v = [sp,sc,sd]
            # print(v)
            mu = list(stats[l])
            alpha = [n/2 for _ in range(3)]
            beta = [(n-1)*v[i]/2 for i in range(3)]
            # print(alpha,beta)
            var_sample = invgamma.rvs(a=alpha, scale=beta)
            mu_sample = norm.rvs(loc=mu, scale=np.sqrt(np.array(var_sample) / n))
            x = norm.rvs(loc=mu_sample, scale=np.sqrt(var_sample))
            U_l = self.w_p*x[0]-self.w_c*x[1]-self.w_d*x[2]
            mydict[l] = x
            mydict2[l] = mu
            mydict3[l] = var_sample
            # if (l == "Gemini 3 Flash low"):
                # if (len(mydict.get("gpt oss",[]))>0  and len(mydict.get("Gemini 3 Flash low",[]))>0):
                #     assert mydict["gpt oss"][0] < mydict["Gemini 3 Flash low"][0] and mydict["gpt oss"][1] < mydict["Gemini 3 Flash low"][1], f"{mydict['gpt oss']}  {mydict['Gemini 3 Flash low']} {mydict2['gpt oss']} {mydict2['Gemini 3 Flash low']} {mydict3['gpt oss']} {var_sample}"
            if (U_l > U_max):
                U_max = U_l
                l_max = l

        # print(U_max)
        # assert l_max == "Gemini 3 Flash low", f"{mydict['gpt oss']}  {mydict['Gemini 3 Flash low']} {mydict2['gpt oss']} {mydict2['Gemini 3 Flash low']} {mydict3['gpt oss']} {mydict3['Gemini 3 Flash low']}"
        # assert mydict2['Gemini 3 Flash low'][0] - mydict2['gpt oss'][0] < 0.1,  f"{mydict['Gemini 3 Flash low'][0] - mydict['gpt oss'][0]} {mydict['gpt oss']}  {mydict['Gemini 3 Flash low']} {mydict2['gpt oss']} {mydict2['Gemini 3 Flash low']} {mydict3['gpt oss']} {mydict3['Gemini 3 Flash low']}"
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

    def process_response(self,response_data, input_list, cost, duration, role, query, P, client, id,node, problem_stmt):
        with self.kblock:
            self.add_tmp_entry(KBEntry(str(role), client, query[-1]["content"], self.embed(problem_stmt).tolist(), None,cost, duration, 1, P))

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
    
#TODO: Implement kb and choose what features to use
class DMVSelector(Selector):

    def __init__(self, model_pool,kb,kblock, **kwargs):
        super().__init__(model_pool)
        self.kb = kb
        self.kblock = kblock
        self.model_to_id = dict()
        self.tmp_entry = []
        self.difficulty_scores = [0.6498, 0.6236, 0.6138, 0.6533, 0.6171, 0.7849, 0.5515, 0.6935, 0.5836, 0.4934,
      0.5542, 0.4922, 0.5647, 0.6573, 0.4436, 0.7134, 0.5769, 0.5208, 0.622,  0.588,
      0.7133, 0.6116, 0.5187, 0.7381, 0.3723, 0.6744, 0.6204, 0.4974, 0.4964, 0.5473]
        self.problem_idx = kwargs.get("problem_idx")
        self.weakmodel = [0.875,  0.875,  0.75,   0.5625, 0.875,  1.,     0.875,  0.8125 ,0.1875 ,0.125,
 0.625,  0.5625, 0.125,  0.375,  0.,     0.9375, 0.0625, 0.25,   0.5,    0.75,
 0.5625, 1.,     0.,     0.75,   0.8125, 0.4375, 0.125,  0.25,   0.,     0.    ]
        self.strongmodel = [1.,     1.,     1.,     1.,     1.,     1.,     0.875,  1.,     0.0625, 0.125,
 0.625,  1.,     0.875,  0.75,   0.,     1.,     0.4375, 0.125,  0.9375, 0.9375,
 0.9375, 1.,    0.6875, 1.,     0.875,  0.9375, 0.5625, 0.5,    0.,     0.0625]
        for i in range(len(model_pool)):
            self.model_to_id[model_pool[i]] = i

    def choose_model(self, query, input_list, role, node_nr):
        if (role == Decision or role == Stop):
            return None
        return self.model_pool[1] if random.random() < 0.5 else self.model_pool[0]

    def add_entries(self, entries):
        with self.kblock:
            self.kb.append(entries)

    def add_tmp_entry(self, entry):
        self.tmp_entry.append(entry)

    def process_response(self,response_data, input_list, cost, duration, role, query, P, client, id, node, sigma=None, **kwargs):
        with self.kblock:
            self.add_tmp_entry(DMVEntry(id, cost, P, self.model_to_id[client] if client is not None else None, node.ratio if role == Decision else None, str(role),sigma, self.difficulty_scores[self.problem_idx]))
    
class DMVEntry:

    def __init__(self, id=None, cost=None, P=None, client=None, ratio=None, role=None, sigma=None, difficulty=None):
        self.id = id
        self.cost = cost
        self.P = P
        self.client = client
        self.ratio = ratio
        self.role = role
        self.sigma = sigma
        self.difficulty=difficulty

    def __str__(self):
        return f"DMVEntry(id={self.id}, cost={self.cost}, P={self.P}, client={self.client})"
    
    def __repr__(self):
        return self.__str__()

class NoneSelector(Selector):
    def __init__(self, model_pool):
        super().__init__(model_pool)

    def choose_model(self, query, input_list, role, node_nr):
        return None
    
    def process_response(self,response_data, input_list, cost, duration, role, query, P, client,id,node,**kwargs):
        pass


class GeneticSelector(Selector):
    # embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    def __init__(self, model_pool,threshold, kb, kblock, w_p, w_c, w_q):
        super().__init__(model_pool)
        self.threshold = threshold
        self.kb = kb
        self.kblock = kblock
        self.w_p = w_p
        self.w_c = w_c
        self.w_q = w_q

    def prepare(self, query, num_nodes):
        def lt(i,j):
            return (sim_q[i].P <= sim_q[j].P and sim_q[i].c >= sim_q[j].c and similarities[i] <= similarities[j]
                    and (sim_q[i].P < sim_q[j].P or sim_q[i].c > sim_q[j].c or similarities[i] < sim_q[j].diff))
        self.num_nodes = num_nodes
        self.embedded_query = self.embed(query).tolist()
        self.query_difficulty = self.estimate_difficulty(query)
        with self.kblock:
            sim_q = [o for o in self.kb]
        similarities = [self.sim(self.embedded_query, o.e) for o in sim_q]
        tmp = []
        for i in range(len(sim_q)):
            dominated = False
            for j in range(len(sim_q)):
                if i == j:
                    continue
                if lt(i,j):
                    dominated = True
                    break
            if not dominated:
                tmp.append(sim_q[i])
        sim_q = tmp
        print("length: ", len(sim_q))
        fitness = np.array([o.P-self.w_c*o.c-self.w_q*(np.exp(-self.sim(self.embedded_query, o.e))**10) for o in sim_q])
        # self.genome = sim_q[np.argmax(fitness)].g
        print([self.sim(self.embedded_query, o.e) for o in sim_q])
        print(fitness, [o.g for o in sim_q])
        softmax_fitness = np.exp(fitness/0.5)/sum(np.exp(fitness/0.5))
        print(softmax_fitness)
        if (len(sim_q) == 1):
            child_genome = sim_q[0].g
            print("only one candidate")
            query_dist = self.sim(self.embedded_query, sim_q[0].e)+abs(self.query_difficulty-sim_q[0].diff)
        else:
            selected = np.random.choice(sim_q, p=softmax_fitness, size=2,replace=False)
            rand = random.randint(0, self.num_nodes-1)
            child_genome = selected[0].g[:rand] + selected[1].g[rand:]
            query_dist = self.sim(self.embedded_query, selected[0].e)+self.sim(self.embedded_query, selected[1].e)+abs(self.query_difficulty-selected[0].diff)+abs(self.query_difficulty-selected[1].diff)
        print(child_genome)
        # mutation
        query_dist = query_dist/4
        query_dist = 0.05 + (0.35-query_dist)/0.3*0.1
        query_dist /= 1.3
        print(query_dist)
        for i in range(len(child_genome)):
            if random.random() < query_dist:
                child_genome[i] = 1-child_genome[i]
        print(child_genome)
        self.genome = child_genome
        # self.genome = [random.randint(0,len(self.model_pool)-1) for i in range(num_nodes)]

    # def prepare(self, query, num_nodes):
    #     with self.kblock:
    #         embeddings = [o.e/np.linalg.norm(o.e) for o in self.kb]
    #     query_embedding = self.embed(query)
    #     query_embedding = query_embedding/np.linalg.norm(query_embedding)



    def choose_model(self, query, input_list, role, node_nr):
        return self.model_pool[self.genome[node_nr]]


    def estimate_difficulty(self, query):
        return 0
        # from scripts.test import model, tokenizer
        # encoded_texts = tokenizer(
        #     query,
        #     return_tensors="pt",
        #     add_special_tokens=True,
        #     max_length=512,
        #     padding="max_length",
        #     truncation=True,
        # )
        # result = model(encoded_texts)
        # features = [result['creativity_scope'][0], result['reasoning'][0], result['contextual_knowledge'][0], result['number_of_few_shots'][0], result['domain_knowledge'][0], result['constraint_ct'][0]]
        
        # return np.dot(features, [ 0.34473186,  0.06209006, -0.05595354, -0.02879512,  0.14553843,  0.08378619])
    
    def add_entries(self, entries):
        with self.kblock:
            self.kb.extend(entries)

    def embed(self, query):
        embedding = self.embed_model.encode(query, normalize_embeddings=True)
        # embedding = [1,1]
        return embedding.reshape(-1)
    
    def sim(self, e1,e2):
        A = np.array(e1)
        B = np.array(e2)
        return np.dot(A,B)/ (np.linalg.norm(A)*np.linalg.norm(B))
    
    def process_response(self,response_data, input_list, cost, duration, role, query, P, client):
        pass
    
class Genom:
    def __init__(self, g = None,q = None,e = None,diff = None,c = None,P = None):
        self.g = g
        self.q = q
        self.e = e
        self.diff = diff
        self.c = c
        self.P = P


    def __str__(self):
        return f"Genom(g={self.g}, q={self.q}, e={self.e}, diff={self.diff}, c={self.c}, P={self.P})"
    
    def __repr__(self):
        return self.__str__()





class MySelector(Selector):
    # embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    encoder: OrdinalEncoder
    def __init__(self, model_pool, threshold, kb, kblock, w_p, w_c, w_d, count_models = dict(), **kwargs):
        super().__init__(model_pool)
        self.kb = kb
        self.kblock = kblock
        self.w_p = w_p
        self.w_c = w_c
        self.perc_agree_array = dict()
        #temporary entries before adding to kb after full problem solve
        self.tmp_entry = []
        self.model_to_id = dict()
        for i in range(len(model_pool)):
            self.model_to_id[model_pool[i]] = i
        self.generator_cost = [1.013471459227468,1.910996716101695,2.840445308123249,3.781838445378155,4.714046610169484]
        self.generator_quality = [0.6695278969957081,0.7203389830508474,0.7598039215686274,0.7783613445378151,0.788135593220339]
    #     self.difficulty_scores = [0.6498, 0.6236, 0.6138, 0.6533, 0.6171, 0.7849, 0.5515, 0.6935, 0.5836, 0.4934,
    #   0.5542, 0.4922, 0.5647, 0.6573, 0.4436, 0.7134, 0.5769, 0.5208, 0.622,  0.588,
    #   0.7133, 0.6116, 0.5187, 0.7381, 0.3723, 0.6744, 0.6204, 0.4974, 0.4964, 0.5473]
        #IMOAnswerBench
        self.difficulty_scores = [0.550, 0.708, 0.504, 0.556, 0.492, 0.602, 0.539, 0.628, 0.340, 0.504,
   0.563, 0.591, 0.680, 0.416, 0.425, 0.369, 0.498, 0.349, 0.592, 0.640,
   0.401, 0.536, 0.483, 0.390, 0.442, 0.466, 0.574, 0.599, 0.512, 0.273,
   0.516, 0.433, 0.379, 0.355, 0.478, 0.295, 0.475, 0.430, 0.310, 0.424,
   0.326, 0.365, 0.456, 0.520, 0.329, 0.312, 0.391, 0.587, 0.431, 0.395,
   0.471, 0.335, 0.215, 0.463, 0.340, 0.433, 0.333, 0.331, 0.320, 0.385,
   0.370, 0.284, 0.467, 0.421, 0.449, 0.466, 0.568, 0.465, 0.219, 0.354,
   0.453, 0.338, 0.486, 0.533, 0.367, 0.377, 0.470, 0.501, 0.541, 0.458,
   0.416, 0.537, 0.435, 0.474, 0.405, 0.523, 0.465, 0.342, 0.464, 0.420,
   0.525, 0.395, 0.471, 0.420, 0.388, 0.545, 0.567, 0.371, 0.589, 0.391]
        #Better difficulty
#         self.difficulty_scores=[0.658, 0.524, 0.508, 0.599, 0.590, 0.699, 0.329, 0.564, 0.442, 0.412,
#    0.390, 0.498, 0.497, 0.474, 0.329, 0.642, 0.470, 0.335, 0.687, 0.507,
#    0.710, 0.541, 0.261, 0.599, 0.330, 0.693, 0.474, 0.452, 0.308, 0.237]
#Aime 25
#         self.difficulty_scores = [0.75,  0.415, 0.594, 0.578, 0.575, 0.534, 0.505, 0.509, 0.609, 0.495, 0.47,  0.386,
#  0.378, 0.409, 0.419, 0.661, 0.654, 0.457, 0.547, 0.413, 0.512, 0.532, 0.455, 0.591,
#  0.614, 0.382, 0.432, 0.485, 0.442, 0.505]
        self.problem_idx = kwargs.get("problem_idx")
#         self.weakmodel = [0.875,  0.875,  0.75,   0.5625, 0.875,  1.,     0.875,  0.8125 ,0.1875 ,0.125,
#  0.625,  0.5625, 0.125,  0.375,  0.,     0.9375, 0.0625, 0.25,   0.5,    0.75,
#  0.5625, 1.,     0.,     0.75,   0.8125, 0.4375, 0.125,  0.25,   0.,     0.    ]
#         self.strongmodel = [1.,     1.,     1.,     1.,     1.,     1.,     0.875,  1.,     0.0625, 0.125,
#  0.625,  1.,     0.875,  0.75,   0.,     1.,     0.4375, 0.125,  0.9375, 0.9375,
#  0.9375, 1.,    0.6875, 1.,     0.875,  0.9375, 0.5625, 0.5,    0.,     0.0625]
        
        

        self.generator_method = kwargs.get("generator_method", "random")
        self.filter_method = kwargs.get("filter_method", "random")
        self.generator_method = "gb"
        self.filter_method = "simple_gb"
        self.use_ancestors = kwargs.get("use_ancestors", False)
        # self.use_ancestors = True

        # best_num = -1
        # linreg = HuberRegressor()
        # linreg.fit([[o] for o in self.difficulty_scores], self.weakmodel)
        # linreg2 = HuberRegressor()
        # linreg2.fit([[o] for o in self.difficulty_scores], self.strongmodel)
        # weakprob = max(min(linreg.predict([[self.difficulty_scores[self.problem_idx]]])[0],1),0)
        # strongprob = max(min(linreg2.predict([[self.difficulty_scores[self.problem_idx]]])[0],1),0)
        # for i in range(5):
        #     prob = 1-(1-weakprob)**(4-i)*(1-strongprob)**(i)
        #     if (prob >= self.w_c):
        #         best_num = i
        #         break
        # result = random.sample(sorted({0,1,2,3}),0 if (best_num == -1) else best_num)
        # result = random.sample(sorted({0,1,2,3}),self.w_c)
        # self.good_generators = result

        with open("build_dataset/equal_answers.json", "r") as f:
            data = json.load(f)
        self.equal_answers = set((str(o[0]),str(o[1])) for o in data)

                


    def choose_model(self, query, input_list, role, node_nr):
        children_agree = self._compute_percentage_agree(input_list,node_nr)
        if (self.use_ancestors):
            ancestors = self._compute_ancestors(input_list)
            input_list = ancestors
        percentage_agree = self._compute_percentage_agree(input_list,node_nr)
        self.perc_agree_array[node_nr] = percentage_agree
        # return self.model_pool[1] if random.random() < 0.5 else self.model_pool[0]
        features = self._compute_features(input_list, node_nr)
        with self.kblock:
            kb = [o for o in self.kb]

        kb_model, reference_elems, keyset = self.initialize(kb,node_nr)
        input_ids = set([o.id for o in input_list])
        best_model = None
        best_val = -np.inf
        mydict = dict()
        for i in range(len(self.model_pool)):
            loc_kb = kb_model[i]
            if (len(loc_kb) == 0):
                continue
            X = self._compute_X(keyset,node_nr,reference_elems,input_ids,i)
            if len(input_list) <= 0:
                #do optimal selection
                q_tmp = [o.P for o in loc_kb if o.id == node_nr and o.client == i]
                c_tmp = [o.cost for o in loc_kb if o.id == node_nr and o.client == i]
                diff_tmp = [[o.difficulty] for o in loc_kb if o.id == node_nr and o.client == i]
                match self.generator_method:
                    case "random":
                        return self.model_pool[1] if random.random() < self.w_c else self.model_pool[0]
                    
                    case "difficulty":
                        if (node_nr in self.good_generators):
                            return self.model_pool[1]
                        else:
                            return self.model_pool[0]

                    #do averaging
                    case "logistic":
                        q_hat = LogisticRegression()
                        q_hat.fit(diff_tmp,q_tmp)
                        q_pred = q_hat.predict_proba([[self.difficulty_scores[self.problem_idx]]])[0][1]
                        c_hat = LinearRegression()
                        c_hat.fit(diff_tmp,c_tmp)
                        c_pred = c_hat.predict([[self.difficulty_scores[self.problem_idx]]])[0]
                
                #Gradient Boosting
                    case "gb":
                        q_hat = GradientBoostingRegressor(
                            n_estimators=20,
                            learning_rate=0.1,
                            max_depth=2,
                            min_samples_leaf=5,
                            subsample=0.8,
                            random_state=42,
                        )
                        q_hat.fit(diff_tmp,q_tmp)
                        q_pred_array = q_hat.predict([[self.difficulty_scores[self.problem_idx]]]).clip(0,1)
                        q_pred = sum(q_pred_array)/len(q_pred_array)

                        c_hat = GradientBoostingRegressor(
                            n_estimators=20,
                            learning_rate=0.1,
                            max_depth=2,
                            min_samples_leaf=5,
                            subsample=0.8,
                            random_state=42,
                        )
                        c_hat.fit(diff_tmp,c_tmp)
                        c_pred_array = c_hat.predict([[self.difficulty_scores[self.problem_idx]]])
                        c_pred = sum(c_pred_array)/len(c_pred_array)
                
                c_hat = LinearRegression()
                c_hat.fit(diff_tmp,c_tmp)
                c_pred = c_hat.predict([[self.difficulty_scores[self.problem_idx]]])[0]
                val = q_pred-self.w_c*c_pred

            else:
                # X0 = self._compute_X(keyset,node_nr,reference_elems,input_ids,0)
                # print("x0:", X0)
                # X1 = self._compute_X(keyset,node_nr,reference_elems,input_ids,1)
                # print("x1:", X1)
                # y0 = [o.cost for o in keyset if o.id == node_nr and o.client == 0]
                # print("y0:", y0)
                # y1 = [o.cost for o in keyset if o.id == node_nr and o.client == 1]
                # print("y1:", y1)
                # c_hat = LinearRegression()
                # c_hat.fit(X0,y0)
                # c_pred_array = c_hat.predict(features)
                # c_pred = sum(c_pred_array)/len(c_pred_array)
                # print("C0:", c_pred)
                # c2_hat = LinearRegression()
                # c2_hat.fit(X1,y1)
                # c2_pred_array = c2_hat.predict(features)
                # c2_pred = sum(c2_pred_array)/len(c2_pred_array)
                # print("C1:", c2_pred)
                # print()
                y_q = [o.P for o in keyset if o.id == node_nr and o.client == i]
                y_c = [o.cost for o in keyset if o.id == node_nr and o.client == i]
                match self.filter_method:
                    case "random":
                        return self.model_pool[1] if random.random() < self.w_c else self.model_pool[0]
                    case "children_agree":
                        return self.model_pool[0] if (children_agree == 1) else self.model_pool[1]

                #Logistic
                    case "logistic":
                        q_hat = LogisticRegression()
                        q_hat.fit(X,y_q)
                        q_pred_array = q_hat.predict_proba(features)
                        q_pred = sum([o[1] for o in q_pred_array])/len(q_pred_array)

                #Gradient Boosting
                    case "simple_gb":
                        q_hat = GradientBoostingRegressor(
                            n_estimators=20,
                            learning_rate=0.1,
                            max_depth=2,
                            min_samples_leaf=5,
                            subsample=0.8,
                            random_state=42,
                        )
                        q_hat.fit(X, y_q)
                        q_pred_array = q_hat.predict(features).clip(0,1)
                        q_pred = sum(q_pred_array)/len(q_pred_array)
                        # c_hat = GradientBoostingRegressor(
                        #     n_estimators=20,
                        #     learning_rate=0.1,
                        #     max_depth=2,
                        #     min_samples_leaf=5,
                        #     subsample=0.8,
                        #     random_state=42,
                        # )
                        # c_hat.fit(X, y_c)
                        # c_pred_array = c_hat.predict(features)
                        # c_pred = sum(c_pred_array)/len(c_pred_array)
                    case "gb":
                        q_hat = GradientBoostingRegressor(
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=3,
                            min_samples_leaf=3,
                            subsample=0.8,
                            random_state=42,
                        )
                        q_hat.fit(X, y_q)
                        q_pred_array = q_hat.predict(features).clip(0,1)
                        q_pred = sum(q_pred_array)/len(q_pred_array)

                #Sigmoid:
                    case "xgb":
                        q_hat = xgb.XGBRegressor(
                            objective="reg:logistic",   # sigmoid output, no transform needed
                            n_estimators=200,
                            learning_rate=0.05,
                            max_depth=3,
                            subsample=0.8,
                            random_state=42,
                        )
                        q_hat.fit(X, y_q)   # pass raw y_q directly — no logit transform
                        q_pred_array = q_hat.predict(features)   # already in (0,1)
                        q_pred = sum(q_pred_array)/len(q_pred_array)

                c_hat = LinearRegression()
                c_hat.fit(X,y_c)
                c_pred_array = c_hat.predict(features)
                c_pred = sum(c_pred_array)/len(c_pred_array)
                val = q_pred-self.w_c*c_pred
            # if i == 0:
            #     mydict[0] = [c_pred, q_pred]
            # if i == 1:
            #     assert val > best_val, f"{val} {best_val} {q_pred} {c_pred} {mydict[0]}"
            
            if (val > best_val):
                best_val = val
                best_model = self.model_pool[i]
        return best_model
    
    def add_entries(self, entries):
        with self.kblock:
            self.kb.append(entries)

    def add_tmp_entry(self, entry):
        self.tmp_entry.append(entry)

    def process_response(self,response_data, input_list, cost, duration, role, query, P, client, id,node, problem_stmt):
        with self.kblock:
            self.add_tmp_entry(FeatureEntry(id, cost, P, self.model_to_id[client], self.perc_agree_array[id],self.difficulty_scores[self.problem_idx], (input_list[0].output) if id >= 4 else None, input_list[1].output if id >= 4 else None))

    def _compute_features(self, input_list: list[Node], node_nr) -> list[list[int]]:
        # return [np.mean([[o.cost, self.model_to_id[o.client]] for o in input_list], axis=0)]
        res = []
        for o in input_list:
            model = self.model_to_id[o.client]
            res.append(o.cost if model == 0 else 0)
            res.append(o.cost if model == 1 else 0)
            res.append(model)
        res.append(self.perc_agree_array[node_nr])
        res.append(self.difficulty_scores[self.problem_idx])
        return [res]
    
    def _compute_X(self, keyset, node_nr, reference_elems, input_ids, i):
        X = []
        for o in keyset:
            if o.id != node_nr or o.client != i:
                continue
            tmp = []
            for ref in reference_elems[o]:
                if ref.id in input_ids:
                    model = ref.client
                    tmp.append(ref.cost if model == 0 else 0)
                    tmp.append(ref.cost if model == 1 else 0)
                    tmp.append(1 if model == 1 else 0)
            tmp.append(o.percentage_agree)
            tmp.append(o.difficulty)
            if (len(tmp) > 1):
                X.append(tmp)
        return X
   
    def _compute_ancestors(self,input_list):
        res = []
        q = []
        for o in input_list:
            q.append(o)
        while len(q) > 0:
            u = q.pop(0)
            res.append(u)
            for v in u.pre:
                q.append(v)

        return res
    
    
    def _compute_percentage_agree(self, input_list, node_nr):
        if len(input_list) == 0:
            return 0
        if ((input_list[0].output, input_list[1].output) in self.equal_answers):
            print(node_nr,"equal")
            return 1
        else:
            print(node_nr,"unequal")
            return 0.5
        percentage_agree = 0
        for o1 in input_list:
            cnt = 0
            for o2 in input_list:
                r1 = parse_result(o1.output)
                r2 = parse_result(o2.output)
                r1 = re.search(r"\d+", r1)
                r2 = re.search(r"\d+", r2)
                if r1 and r2:
                    if int(r1.group()) == int(r2.group()):
                        cnt += 1
            percentage_agree = max(percentage_agree, cnt)
        if (len(input_list) == 0):
            percentage_agree = 0
        else:
            percentage_agree /= len(input_list)

        return percentage_agree
    
    def initialize(self, neighborhood, node_nr):
        kb_model = dict()
        reference = dict()
        reference_elems = dict()
        keyset = []
        for i in range(len(self.model_pool)):
            kb_model[i] = []
        for o in neighborhood:
            model_nr = None
            for elem in o:
                if elem.id == node_nr:
                    # print(elem.id)
                    model_nr = elem.client
                    reference_elem = elem
                    reference_elems[reference_elem] = []
                    keyset.append(reference_elem)
                    break
            # print(model_nr)
            if model_nr is None:
                continue
            for elem in o:
                kb_model[model_nr].append(elem)
                reference[elem] = reference_elem
                reference_elems[reference_elem].append(elem)

        return kb_model, reference_elems, keyset


class FeatureEntry:

    def __init__(self, id=None, cost=None, P=None, client=None, percentage_agree=None, difficulty=None, output_1=None,output_2=None):
        self.id = id
        self.cost = cost
        self.P = P
        self.client = client
        self.percentage_agree = percentage_agree
        self.difficulty = difficulty
        self.output_1 = output_1
        self.output_2 = output_2

    def __str__(self):
        return f"FeatureEntry(id={self.id}, cost={self.cost}, P={self.P}, client={self.client})"
    
    def __repr__(self):
        return self.__str__()
    

class ManualSelector(Selector):

    def __init__(self, model_pool, model):
        super().__init__(model_pool)
        self.model = model


    #use return self.model_pool[node_nr//4] for creating generator dataset
    def choose_model(self, query, input_list, role, node_nr):
        return self.model_pool[self.model]

    def process_response(self,response_data, input_list, cost, duration, role, query, P, client, id,node,**kwargs):
        pass


class BitwiseSelector(Selector):

    def __init__(self, model_pool, iteration):
        super().__init__(model_pool)
        self.iteration = iteration

    def choose_model(self, query, input_list, role, node_nr):
        model = (self.iteration >> (node_nr%7))&1
        return self.model_pool[model]

    def process_response(self,response_data, input_list, cost, duration, role, query, P, client, id,node):
        pass