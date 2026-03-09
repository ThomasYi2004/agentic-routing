import random
import re
import threading

from sklearn.linear_model import LinearRegression, LogisticRegression
from agent_route.agents.genselect_components import parse_result
from agent_route.agents.graph import Node


class Generator(Node):
    prompt: str
    
    def __init__(self, index, model_selector, graph_id):
        super().__init__(index,Generator,model_selector)
        self.graph_id = graph_id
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
        except IndexError:
            print(response_data)
            # print(response_data[-1])
            return False, None
        # print(self.output)
        try:
            text = parse_result(self.output)
        except AttributeError:
            print(response_data)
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
    
    def __init__(self, index, model_selector, graph_id):
        super().__init__(index, Decision, model_selector)
        self.graph_id = graph_id
        self.w_c = 0.5

    def prepare_query(self, problem_statement, input_list):
        return ""
    
    def process_response(self, response_data, input_list, **kwargs):
        print("id:",self.id)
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
        for key in self.count_votes_local:
            if (self.count_votes_local[key] == maxi and key != max_key):
                no_maj = True
        self.ratio = maxi/(self.num_votes_local)
        self.output = max_key
        sigma = False if no_maj else (max_key == self.graph.answer)
        self.model_selector.process_response(response_data, input_list, sigma=sigma,**kwargs)
        if (self.stop(maxi, self.ratio)):
            return True, 0
        else:
            # print(min(len(self.post)-1,1))
            return True, min(len(self.post)-1,1)
        
    def format_response(self, response_data):
        return self.output
    
    def stop(self,maxi,ratio):
        return False
        # return True if random.random() < 1/(6-(self.id+2)/3) else False
    
        # return maxi/(self.num_votes_local+1) >= 0.75
        with self.graph.kblock:
            kb = [o for o in self.graph.kb]
                        
        features = []
        num_generators = ((self.id+2)/3)
        count_models = dict()
        cost = 0
        # for i in range(0,self.id,3):
        #     node = self.graph.nodes[i]
        #     model = node.client
        #     count_models[model]=count_models.get(model,0)+1
        #     # features.append(node.cost)
        #     cost += node.cost
        # features.append(cost/num_generators)
        # for model in self.graph.client_names:
        #     features.append(count_models.get(model, 0)/num_generators)
        features.append(ratio)
        features.append(self.graph.nodes[self.id-1].cost)
        features = [features]

        count_models.clear()
        max_val = -2e9
        stopped_val = None
        for stopped in [False, True]:
            X = []
            y_q = []
            for l in kb:
                if len(l)/2 < (self.id+2)/3 or (len(l)/2 == (self.id+2)/3) != stopped:
                    continue
                cost = 0
                oid = (self.id+2)//3*2-2
                tmp = []
                tmp.append(l[oid+1].ratio)
                tmp.append(l[oid].cost)
                X.append(tmp)
                y_q.append(l[oid].P)
                # for oid in range(0,(self.id+2)/3*2,2):

                    # tmp = []
                    # o = l[oid]
                    # model = o.client
                    # count_models[model]=count_models.get(model,0)+1
                    # cost += o.cost
                    # num_gen = oid/2+1
                    # if ((oid == (len(l)-2)) == stopped):
                    #     norm_cost = cost/num_gen
                    #     tmp.append(norm_cost)
                    #     for model in range(len(self.graph.client_names)):
                    #         tmp.append(count_models.get(model, 0)/num_gen)
                    #     tmp.append(l[oid+1].ratio)
                    #     X.append(tmp)
                    #     y_q.append(o.P)
                        # y_c.append(?)
            print(X)
            if len(X) > 1:
                q_hat = LogisticRegression()
                q_hat.fit(X,y_q)
                q_pred_array = q_hat.predict_proba(features)
                q_pred = sum([o[1] for o in q_pred_array])/len(q_pred_array)
                val = q_pred-self.w_c*(0 if stopped else 1)
                print(q_pred)
            
                if val > max_val:
                    stopped_val = stopped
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