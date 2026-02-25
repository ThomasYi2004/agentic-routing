import copy
import random
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override
from hashlib import md5

import regex
from sklearn.linear_model import LinearRegression, LogisticRegression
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

    def choose_model(self, query, input_list, role, node_nr):

        # return random.choice(self.model_pool)
        return self.model_pool[0] if random.random() < 0.5 else self.model_pool[1]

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


class GeneticSelector(Selector):
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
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
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")

    def __init__(self, model_pool, threshold, kb, kblock, w_p, w_c, w_d, count_models = dict()):
        super().__init__(model_pool)
        self.kb = kb
        self.kblock = kblock
        self.w_p = w_p
        self.w_c = w_c
        #temporary entries before adding to kb after full problem solve
        self.tmp_entry = []

    def choose_model(self, query, input_list, role, node_nr):

        return random.choice(self.model_pool)
        features = [o.cost for o in input_list]
        with self.kblock:
            kb = [o for o in self.kb]

        neighborhood = kb
        kb_model = [[o for o in neighborhood if o[node_nr].model == model] for model in self.model_pool]
        input_ids = [o.id for o in input_list]
        best_model = None
        best_val = -np.inf
        for i in range(len(self.model_pool)):
            loc_kb = kb_model[i]
            if (len(loc_kb) == 0):
                continue
            X = [[o[i].cost for i in input_ids] for o in loc_kb]
            if len(X) == 0:
                #do averaging
                q_hat = sum([o[node_nr].P for o in loc_kb])/len(loc_kb)
                c_hat = sum([o[node_nr].c for o in loc_kb])/len(loc_kb)
                val = q_hat-self.w_c*c_hat
            else:
                y_q = [o.P for o in loc_kb]
                q_hat = LogisticRegression()
                q_hat.fit(X,y_q)

                y_c = [o.c for o in loc_kb]
                c_hat = LinearRegression()
                c_hat.fit(X,y_c)
                val = q_hat.predict_proba(features)[0][1]-self.w_c*c_hat.predict(features)[0]
            if (val > best_val):
                best_val = val
                best_model = self.model_pool[i]
        # print(best_model)
        return best_model
    
    def add_entries(self, entries):
        with self.kblock:
            self.kb.append([entries])

    def add_tmp_entry(self, entry):
        self.tmp_entry.append(entry)

    def process_response(self,response_data, input_list, cost, duration, role, query, P, client, id):
        with self.kblock:
            self.add_tmp_entry(FeatureEntry(id, cost, P, client))

class FeatureEntry:

    def __init__(self, id=None, cost=None, P=None, client=None):
        self.id = id
        self.cost = cost
        self.P = P
        self.client = client

    def __str__(self):
        return f"KBEntry(id={self.id}, cost={self.cost}, P={self.P}, client={self.client})"
    
    def __repr__(self):
        return self.__str__()