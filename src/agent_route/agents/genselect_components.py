from agent_route.agents import Node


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
        self.model_selector.process_response(response_data, input_list, **kwargs)
        return True, self.output
    
    def format_response(self, response_data):
        return response_data[-1]["content"]

class Filter(Node):
    prompt: str
    
    def __init__(self, index, model_selector):
        super().__init__(index, Filter, model_selector)

    def prepare_query(self, problem_statement, input_list):
        tmp = []
        for i in input_list:
            if (i.output != None):
                 tmp.append(i.output) 
        input_list = tmp
        sols = ""
        for i in range(len(input_list)):
                sols += "Proof " + str(i) + "\n"
                sols += str(input_list[i]) + "\n"
                sols += "\n"
        query = [
            {"role": "user", "content": Filter.prompt.format(problem=problem_statement, solutions = sols)}
        ]
        return query
    
    def process_response(self, response_data, input_list, **kwargs):
        text = response_data[-1]["content"].splitlines()[-1]
        try:
            ind = text.split("FINAL ANSWER:")[1].strip()
        except IndexError:
            self.fail = True
            self.output = input_list[0].output
            self.model_selector.process_response(response_data, input_list, **kwargs)
            return False, None
        self.model_selector.process_response(response_data, input_list, **kwargs)
        if (ind.isdigit() and int(ind) >= 0 and int(ind) < len(self.pre)):
            self.output = input_list[int(ind)].output
            return True, input_list[int(ind)].output
        else:
            self.output = input_list[0].output
            self.fail = True
            return False, input_list[0].output
        
    def format_response(self, response_data):
        return response_data[-1]["content"]
        
class Brancher(Node):
    prompt: str

    def __init__(self, index, model_selector):
        super().__init__(index, Brancher, model_selector)
        self.query = None

    def prepare_query(self, problem_statement, input_list):
        tmp = []
        for i in input_list:
            if (i.output != None):
                 tmp.append(i.output) 
        input_list = tmp
        sols = ""
        for i in range(len(input_list)):
                sols += "Proof " + str(i) + "\n"
                sols += input_list[i] + "\n"
                sols += "\n"
        self.query = [
            {"role": "user", "content": Brancher.prompt.format(problem=problem_statement, solutions = sols)}
        ]
        return self.query

    def process_response(self, response_data, input_list, cost, duration):
         self.output = self.query[-1]["content"]
         return self.output
    
def set_prompts(prompt_dict):
    Generator.prompt = prompt_dict["generator"]["prompt"]
    Filter.prompt = prompt_dict["filter"]["prompt"]
    Brancher.prompt = prompt_dict["brancher"]["prompt"]