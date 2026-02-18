import threading
from agent_route.agents.graph import Node


class Generator(Node):
    prompt: str
    
    def __init__(self, index, model_selector):
        super().__init__(index,Generator,model_selector)

    def prepare_query(self, problem_statement, input_list):
        query = [
            {"role": "user", "content": Generator.prompt.format(problem=problem_statement)}
        ]
        return query
    
    def process_response(self, response_data, input_list, **kwargs):
        self.output = response_data[-1]["content"]
        try:
            text = self.output.splitlines()[-1]
            answer = text.split("FINAL ANSWER:")[1].strip()
        except IndexError:
            return False, None
        
        try:
            _ = int(answer)
        except ValueError:
            return False, None
        self.model_selector.process_response(response_data, input_list, **kwargs)
        Decision.num_votes += 1
        return True, self.output
    
    def format_response(self, response_data):
        return response_data[-1]["content"]
    

class Decision(Node):
    count_votes = dict()
    #lock probably not needed
    lock = threading.Lock()
    num_votes = 0
    
    def __init__(self, index, model_selector):
        super().__init__(index, Decision, model_selector)

    def prepare_query(self, problem_statement, input_list):
        return ""
    
    def process_response(self, response_data, input_list, **kwargs):
        for i in range(len(input_list)):
            output = input_list[i].output
            text = output.splitlines()[-1]
            answer = int(text.split("FINAL ANSWER:")[1].strip())
            with Decision.lock:
                Decision.count_votes[answer] = Decision.count_votes.get(answer, 0) + 1
                
        maxi = 0
        max_key = None
        for key in Decision.count_votes:
            if (Decision.count_votes[key] > maxi):
                maxi = Decision.count_votes[key]
                max_key = key
        self.output = max_key
        if (maxi/(Decision.num_votes+1) >= 0.75):
            print("hi")
            return True, 0
        else:
            print(min(len(self.post)-1,1))
            return True, min(len(self.post)-1,1)
        
    def format_response(self, response_data):
        return self.output
    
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