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
    
    def process_response(self, response_data):
        self.output = response_data[-1]["content"]
        return self.output

class Filter(Node):
    prompt: str
    
    def __init__(self, index, model_selector):
        super().__init__(index, Filter, model_selector)

    def prepare_query(self, problem_statement, input_list):
        input_list = [n.output for n in input_list]
        sols = ""
        for i in range(len(input_list)):
                sols += "Proof " + str(i) + "\n"
                sols += input_list[i] + "\n"
                sols += "\n"
        query = [
            {"role": "user", "content": Filter.prompt.format(problem=problem_statement, solutions = sols)}
        ]
        return query
    
    def process_response(self, response_data):
        self.output = response_data[-1]["content"]
        return self.output
    
def set_prompts(prompt_dict):
    Generator.prompt = prompt_dict["generator"]["prompt"]
    print(Generator.prompt)
    Filter.prompt = prompt_dict["filter"]["prompt"]