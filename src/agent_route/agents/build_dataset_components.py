import re

from agent_route.agents import Node


class Generator(Node):
    prompt: str
    
    def __init__(self, index, model_selector, past_answers, past_answers_index, llmjudge):
        super().__init__(index,Generator,model_selector)
        self.past_answers = past_answers
        self.past_answers_index = past_answers_index
        self.llmjudge = llmjudge

    def prepare_query(self, problem_statement, input_list):
        query = [
            {"role": "user", "content": Generator.prompt.format(problem=problem_statement)}
        ]
        return query
    
    def process_response(self, response_data, input_list, **kwargs):
        try:
            tmp = self.past_answers[self.graph.problem_idx]
            self.output = tmp[self.past_answers_index]
            self.cost = -1
            # self.output = self.past_answers[self.graph.problem_idx]['answers'][self.past_answers_index]
            # self.cost = self.past_answers[self.graph.problem_idx]['costs'][self.past_answers_index]
        except KeyError:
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
        if not match and not self.llmjudge:
            return False, self.output
        return True, self.output
    
    def format_response(self, response_data):
        try:
            return response_data[-1]["content"]
        except:
            return None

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
        try:
            text = response_data[-1]["content"]
        except KeyError:
            print(response_data)
            print(response_data[-1])
            return False, None
        self.text = text
        try:
            text = parse_result(text)
        except AttributeError:
            print(response_data)
            return False,None
        match = re.search(r"\d+", text)
        if match:
            ind = int(match.group())
        else:
            self.fail = True
            self.output = input_list[0].output
            self.model_selector.process_response(response_data, input_list, **kwargs)
            return False, None
        self.model_selector.process_response(response_data, input_list, **kwargs)
        if (ind >= 0 and ind < len(self.pre)):
            self.output = input_list[ind].output
            return True, input_list[ind].output
        else:
            self.output = input_list[0].output
            self.fail = True
            return False, input_list[0].output
        
    def format_response(self, response_data):
        try:
            return response_data[-1]["content"] if response_data is not None else None
        except:
            return None
    
def set_prompts(prompt_dict):
    Generator.prompt = prompt_dict["generator"]["prompt"]
    Filter.prompt = prompt_dict["filter"]["prompt"]
    LLMJudgeEqual.prompt = prompt_dict["llmjudgeequal"]["prompt"]

def set_prompts_generator(prompt_dict):
    Generator.prompt = prompt_dict["generator"]["prompt"]

def parse_result(result):
    result = result.splitlines()
    if (len(result) > 1):
        return result[-2]+"\n"+result[-1]
    elif len(result) == 1:
        return result[-1]
    else:
        print("splitlines error", result)
        return ""
    
class LLMJudgeEqual(Node):
    prompt: str
    
    def __init__(self, index, model_selector):
        super().__init__(index, Filter, model_selector)

    def prepare_query(self, problem_statement, input_list):
        sols = input_list
        query = [
            {"role": "user", "content": LLMJudgeEqual.prompt.format(problem=problem_statement, solution1 = sols[0].output,solution2=sols[1].output)}
        ]
        return query
    
    def process_response(self, response_data, input_list, index,**kwargs):
        try:
            text = response_data[-1]["content"]
        except KeyError:
            print(response_data)
            print(response_data[-1])
            return False, None
        try:
            text = parse_result(text)
        except AttributeError:
            print(response_data)
            return False,None
        #     return False, None
        match = re.search(r"\b(yes|no)\b", text, re.IGNORECASE)

        if match:
            self.output = match.group(0).lower()
            self.model_selector.process_response(response_data, input_list, **kwargs)
            return True, None
        else:
            print("No match found")
            self.fail = True
            self.output = "no"
            self.model_selector.process_response(response_data,input_list,**kwargs)
            return False, None
        
    def format_response(self, response_data):
        return response_data[-1]["content"] if response_data is not None else None