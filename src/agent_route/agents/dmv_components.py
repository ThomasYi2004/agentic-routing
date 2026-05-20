import random
import re
import threading

from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor
from agent_route.agents.genselect_components import parse_result
from agent_route.agents.graph import Node
import statsmodels.api as sm
import xgboost as xgb

class Generator(Node):
    prompt: str
    
    def __init__(self, index, model_selector, graph_id, problem_idx):
        super().__init__(index,Generator,model_selector)
        self.graph_id = graph_id
        self.problem_idx = problem_idx
        with Decision.global_lock:
            if not Decision.init_dict.get(graph_id, False):
                Decision.init_dict[graph_id] = True
                Decision.count_votes[graph_id] = dict()
                Decision.num_votes[graph_id] = 0
                Decision.lock[graph_id] = threading.Lock()

    def prepare_query(self, problem_statement, input_list):
        query = [
            {"role": "user", "content": Generator.prompt.format(problem=problem_statement)}
        ]
        return query
    
    def process_response(self, response_data, input_list, **kwargs):
        try:
            self.output = response_data[-1]["content"]
        except Exception as e:
            print(response_data, e)
            # print(response_data[-1])
            return False, None
        # print(self.output)
        try:
            text = parse_result(self.output)
        except Exception as e:
            print(response_data, e)
            return False,None
        match = re.search(r"\d+", text)


        self.model_selector.process_response(response_data, input_list, **kwargs)
        Decision.num_votes[self.graph_id] += 1
        if not match:
            return False, None
        return True, self.output
    
    def format_response(self, response_data):
        try:
            return response_data[-1]["content"]
        except:
            return None
    

class Decision(Node):
    count_votes = dict()
    #lock probably not needed
    global_lock = threading.Lock()
    init_dict = dict()
    lock = dict()
    num_votes = dict()
    
    def __init__(self, index, model_selector, graph_id,w_c, problem_idx):
        super().__init__(index, Decision, model_selector)
        self.graph_id = graph_id
        self.w_c = w_c
        self.problem_idx = problem_idx
        self.difficulty_scores = [0.6498, 0.6236, 0.6138, 0.6533, 0.6171, 0.7849, 0.5515, 0.6935, 0.5836, 0.4934,
      0.5542, 0.4922, 0.5647, 0.6573, 0.4436, 0.7134, 0.5769, 0.5208, 0.622,  0.588,
      0.7133, 0.6116, 0.5187, 0.7381, 0.3723, 0.6744, 0.6204, 0.4974, 0.4964, 0.5473]

    def prepare_query(self, problem_statement, input_list):
        return ""
    
    def process_response(self, response_data, input_list, **kwargs):
        self.count_votes_local = Decision.count_votes[self.graph_id]
        self.num_votes_local = Decision.num_votes[self.graph_id]
        self.lock_local = Decision.lock[self.graph_id]
        for i in range(len(input_list)):
            output = input_list[i].output
            text = parse_result(output)
            match = re.search(r"\d+", text)
            answer = int(match.group())
            with self.lock_local:
                self.count_votes_local[answer] = self.count_votes_local.get(answer, 0) + 1
                
        maxi = 0
        max_key = None
        no_maj = False
        for key in self.count_votes_local:
            if (self.count_votes_local[key] > maxi):
                maxi = self.count_votes_local[key]
                max_key = key
        max_key_set = set([])
        for key in self.count_votes_local:
            if (self.count_votes_local[key] == maxi):
                max_key_set.add(key)
        if self.graph.answer in max_key_set:
            no_maj = True
        self.ratio = maxi/(self.num_votes_local)
        self.output = max_key
        sigma = 1/len(max_key_set) if no_maj else (1 if max_key == self.graph.answer else 0)
        self.model_selector.process_response(response_data, input_list, sigma=sigma,**kwargs)
        if (self.stop(maxi, self.ratio)):
            return True, 0
        else:
            # print(min(len(self.post)-1,1))
            return True, min(len(self.post)-1,1)
        
    def format_response(self, response_data):
        return self.output
    
    def stop(self,maxi,ratio):
        return True if self.id == 4 else False
        # print(self.id, self.w_c)
        # return True if self.id == self.w_c else False
        # return True if random.random() < 1/(6-(self.id+2)/3) else False
        threshold=self.w_c
        # print(threshold, maxi,self.num_votes_local)
        # return maxi/(self.num_votes_local+1) >= threshold
        with self.graph.kblock:
            kb = [o for o in self.graph.kb]
                        
        features = []
        count_models = dict()
        cost = 0
        features.append(ratio)
        features.append(self.graph.nodes[self.id-1].cost)
        features.append(self.difficulty_scores[self.problem_idx])
        features_with_const = features.copy()
        features_with_const.insert(0,1)
        features = [features]
        features_with_const = [features_with_const]

        count_models.clear()
        max_val = -2e9
        stopped_val = None
        kb_ind = (self.id+2)//3*2-1
        for stopped in [False, True]:
            if not stopped:
                ind_set = [i for i in range(kb_ind+2,10,2)]
            else:
                ind_set = [kb_ind]
            for ind in ind_set:
                X = []
                y_q = []
                for l in kb:
                    if (len(l) <= ind):
                        continue
                    cost = 0
                    oid = kb_ind-1
                    tmp = []
                    tmp.append(l[oid+1].ratio)
                    tmp.append(l[oid].cost)
                    tmp.append(l[oid].difficulty)
                    X.append(tmp)
                    y_q.append(l[ind].sigma)
                if len(X) > 1:
                    # LogisticReg:
                    X = sm.add_constant(X, has_constant="add")
                    q_hat = sm.GLM(y_q, X, family=sm.families.Binomial())
                    q_hat = q_hat.fit_regularized(alpha=0.1, L1_wt=0.0)
                    print("Features:", features_with_const, X)
                    q_pred_array = q_hat.predict(features_with_const)
                    # print(q_hat.predict([1,1,0]),q_hat.predict([1,1,5]),q_hat.predict([1,0.1,0]),q_hat.predict([1,0.1,5]))
                    
                    # Gradient boosting:
                    # q_hat = GradientBoostingRegressor(
                    #     n_estimators=20,
                    #     learning_rate=0.05,
                    #     max_depth=3,
                    #     min_samples_leaf=3,
                    #     subsample=0.8,
                    #     random_state=42,
                    # )
                    # q_hat.fit(X, y_q)
                    # q_pred_array = q_hat.predict(features)
                    # print(
                    #     q_hat.predict([[1, 0, 0.5]]),
                    #     q_hat.predict([[1, 5, 0.5]]),
                    #     q_hat.predict([[0.1, 0, 0.5]]),
                    #     q_hat.predict([[0.1, 5, 0.5]]),
                    # )

                    #Sigmoid:
                    # q_hat = xgb.XGBRegressor(
                    #     objective="reg:logistic",   # sigmoid output, no transform needed
                    #     n_estimators=200,
                    #     learning_rate=0.05,
                    #     max_depth=3,
                    #     subsample=0.8,
                    #     random_state=42,
                    # )
                    # q_hat.fit(X, y_q)   # pass raw y_q directly — no logit transform

                    # q_pred_array = q_hat.predict(features)   # already in (0,1)

                    
                    q_pred = q_pred_array[0]
                    prev_gen = [self.graph.nodes[i].cost for i in range(0,kb_ind,3)]
                    cost = sum(prev_gen)+sum(prev_gen)/len(prev_gen)*(ind-self.id)/2

                    val = q_pred-self.w_c*cost
                    print(stopped, ind,self.w_c, q_pred,cost, val)
                    if val > max_val:
                        stopped_val = stopped
                        max_val = val
        return stopped_val

        

        
            
        
    
class Stop(Node):
    def __init__(self, index, model_selector):
        super().__init__(index, Stop, model_selector)

    def prepare_query(self, problem_statement, input_list):
        return ""
    
    def process_response(self, response_data, input_list, **kwargs):
        self.output = input_list[0].output
        return True, input_list[0].output
    
    def format_response(self, response_data):
        return self.output


def set_prompts(prompt_dict):
    Generator.prompt = prompt_dict["generator"]["prompt"]