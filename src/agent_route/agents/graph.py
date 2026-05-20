from concurrent.futures import ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
import json
import threading
from loguru import logger

from agent_route.agents import BaseAgent

class Graph(BaseAgent):

    def __init__(self, batch_idx, problem_idx, run_idx, solver_config):
        super().__init__(batch_idx,problem_idx,run_idx,solver_config)
        self.indices = set()
        self.num_nodes = 0
        self.adj = dict()    #start_idx -> [end_idx]
        self.inv_adj = dict()
        self.nodes = dict()       #idx -> Node
        self.end_node = None
        self.current_step = 0
        self.log_index = f"StaticMathAgent-P{self.problem_idx}-R{self.run_idx}"
        self.checkpoint_lock = threading.Lock()
        # with open(f"build_dataset/save_dmv_{self.dataset}.json", "r") as f:
        #     data = json.load(f)
        self.saved_gens = None
        # self.generator_dataset = f"build_dataset/save_imo_{self.dataset}.json"
        # with open(f"build_dataset/save_all_imo_{self.dataset}.json", "r") as f:
        #     data = json.load(f)
        # self.saved_all = data
        self.saved_all = None
        # with open(f"build_dataset/correct_answers.json","r") as f:
        #     self.correct_answers = set(json.load(f))

    def add_node(self, node, is_end_node = False):
        node.graph = self
        self.num_nodes += 1
        self.adj[node.id] = []
        self.inv_adj[node.id] = []
        self.nodes[node.id] = node
        self.indices.add(node.id)
        if (is_end_node):
            self.end_node = node.id

    def add_edge(self, u, v):
        self.adj[u].append(v)
        self.inv_adj[v].append(u)
        self.nodes[u].post.append(self.nodes[v])
        self.nodes[v].pre.append(self.nodes[u])
        self.nodes[v].num_deps += 1

    def get_necessary_nodes(self, u):
        return set(self.nodes.keys())
        all_nodes = {u}
        for input_node in self.inv_adj[u]:
            necessary_nodes = self.get_necessary_nodes(input_node)
            all_nodes.update(necessary_nodes)
        return all_nodes
    
    def compute_ind(self, ind, component):
        return 64*ind+8*component.pre[0].index+component.pre[1].index
    
    def pregen_response(self, client_name,component):
        data = self.saved_all
        mydict = dict()
        for i in range(100):
            mydict[i] = dict()
            for o in data[i]:
                mydict[i][o['index']] = o
        if (client_name == self.client_names[0]):
            ind = 0
        else:
            ind = 1
        if (component.id <4):
            index = component.id+4*ind
            with open(self.generator_dataset, "r") as f:
                save_gen = json.load(f)
            return [{"content":save_gen[self.problem_idx]["answers"][component.id+4*ind]}], save_gen[self.problem_idx]["costs"][component.id+4*ind], 0,index
        elif (component.id == 7):
            if component.pre[0].output in self.correct_answers:
                print("yes")
                return [{"content": "yes"}],0,0,-1
            else:
                print("no")
                return [{"content": "no"}],0,0,-1
        index = self.compute_ind(ind, component)
        return [{"content": mydict[self.problem_idx][index]['text']}], mydict[self.problem_idx][index]['cost'], 0,index
        
    
    def _caller(self, node_id):
        component = self.nodes[node_id]
        query = component.prepare_query(self.problem_statement, component.pre)
        client_name = component.select_model(self.problem_statement, component.pre, component.component_class)
        component.client = client_name
        index = None
        if (client_name is not None):
            if (self.saved_gens):
                response = [{"content": self.saved_gens[self.problem_idx]["answers"][node_id//3]}]
                cost = self.saved_gens[self.problem_idx]["costs"][node_id//3]
                duration = 0
            elif (self.saved_all):
                response, cost, duration, index = self.pregen_response(client_name, component)
            else:
                response, cost, duration = self._query(self.name_client[client_name], query)
        else:
            response, cost, duration = "", 0, 0
        component.cost = cost
        ok, output = component.process_response(response, component.pre, cost=cost, duration=duration, role=component.component_class, query=query,P=1,client=client_name, id=component.id,node=component, index = index, problem_stmt = self.problem_statement)
        response = component.format_response(response)
        with self.checkpoint_lock:
            self._add_history(
                step=node_id,
                timestep=self.current_step,
                conversation=response,
                adj=self.adj[node_id],
                role=type(component).__name__,
                model=client_name,
                cost=cost,
                duration=duration,
                ok=ok
            )
            self._save_checkpoint()
        logger.debug(f"[{self.log_index}] Completed component {component} at step {self.current_step}")
        self.current_step += 1
        return ok, output, component.component_class
    
    def execute(self):
        from agent_route.agents.dmv_components import Decision,Stop
        max_workers = self.max_workers
        necessary_nodes = self.get_necessary_nodes(self.end_node)
        can_start_nodes = set()
        for id in self.indices:
            if (self.nodes[id].num_deps == 0 and id in necessary_nodes):
                can_start_nodes.add(id)
            
        completed = set()
        futures = {}
        in_flight_nodes = set()
        active_workers = 0
        with ThreadPoolExecutor(max_workers=max_workers) as executor:

            while True:
                if self.nodes[self.end_node].is_ready() and not futures:
                    break

                nodes_to_process = can_start_nodes-completed-in_flight_nodes
                
                while nodes_to_process and active_workers < max_workers:

                    n = nodes_to_process.pop()

                    future = executor.submit(self._caller, n)
                    active_workers += 1
                    futures[future] = n
                    in_flight_nodes.add(n)

                if not futures:
                    if self.nodes[self.end_node].is_ready():
                        break
                    print("No runnable tasks and end node not ready. Possible dependency deadlock.")
                    return self.nodes[self.end_node]
                    # raise RuntimeError(
                    #     "No runnable tasks and root node not ready. Possible dependency deadlock."
                    # )
                
                # Wait for at least one task to complete
                done, _ = wait(futures.keys(), return_when=FIRST_COMPLETED)

                for future in done:
                    n = futures.pop(future)
                    in_flight_nodes.remove(n)
                    active_workers -= 1

                    try:
                        ok, output, component_class = future.result()
                        completed.add(n)
                        if (component_class == Stop):
                            return self.nodes[n]
                        if (ok):
                            for i in range(len(self.nodes[n].post)):
                                if (component_class != Decision or output == i):
                                    v = self.nodes[n].post[i]
                                    v.num_deps -= 1
                                    if v.num_deps == 0:
                                        can_start_nodes.add(v.id)
                    except Exception as e:
                        logger.error(f"Error processing node {n}: {e}")
                        # Optional: cancel remaining futures to stop background work
                        for f in futures:
                            f.cancel()
                        raise
        
        return self.nodes[self.end_node]

            


class Node:

    def __init__(self, index, component_class, model_selector):
        self.component_class = component_class
        self.id = index
        self.pre = []   #:[Node]
        self.post = []
        self.output = None
        self.num_deps = 0
        self.model_selector = model_selector
        self.prompt = None
        self.client = None
        self.cost = None
        self.graph = None
        self.text = None

    def is_ready(self):
        return self.output is not None
    
    def can_start(self):
        if len(self.pre) == 0:
            return True
        for n in self.pre:
            if not n.is_ready():
                return False    
        return True
    
    def select_model(self, prompt, input_list, role):
        self.client = self.model_selector.choose_model(prompt, input_list, role, self.id)
        return self.client

    

