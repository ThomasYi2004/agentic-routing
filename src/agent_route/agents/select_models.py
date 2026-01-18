import copy
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override
from hashlib import md5

import regex
from loguru import logger

from agent_route.api_client import APIClient
from agent_route.agents import Node
import numpy as np

class Selector:
    
    def __init__(self, model_pool):
        self.model_pool = model_pool

    def choose_model(self, prompt, input_list):
        pass

class GenselectSelector(Selector):
    
    def __init__(self, model_pool, threshold):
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