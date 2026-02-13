import copy
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, override
from hashlib import md5

import regex
from loguru import logger

from agent_route.api_client import APIClient
from agent_route.agents import BaseAgent, SolverResponse
from agent_route.tools.code_execution import execute_code, execute_code_long
from agent_route.tools.query_knowledge import query_knowledge
from agent_route.tools.submit_answer import submit_answer


class EulerAgent(BaseAgent):
    """
    An agent for Project Euler problems.
    """


    def __init__(self, batch_idx, problem_idx, run_idx, solver_config):
        super().__init__(batch_idx, problem_idx, run_idx, solver_config)
        self.model_config = solver_config["model_config"]
        self.scaffold_config = solver_config["scaffold_config"]
        self.tool_specs = self.scaffold_config["tool_specs"]
        self.euler_problem_idx = 942 + problem_idx  # Project Euler problem IDs start at 943

        # create a hash that is unique to this model + relevant scaffold params
        stringify_params = str(self.model_config) + str(self.scaffold_config)
        # time independent hash
        parameter_hash = md5(stringify_params.encode('utf-8')).hexdigest()[:8]

        self.RUN_ID = self.scaffold_config["run_idx"].format(
            model_name=self.model_config["model"].replace("/", "--"),
            problem_id=self.problem_idx,
            parameter_hash=parameter_hash,
        )

        # Load summaries
        with open(self.scaffold_config["summaries_path"], "r") as f:
            self.summaries = "\n".join(line.strip() for line in f)
        with open(self.scaffold_config["summaries_compressed_path"], "r") as f:
            self.summaries_compressed = "\n".join(line.strip() for line in f)

        # Simple client with no tools
        simple_client_args = copy.deepcopy(self.model_config)
        simple_client_args["max_tool_calls"] = 0
        simple_client_args["tools"] = []
        self.simple_client = APIClient(**simple_client_args)

        # Base Solver
        base_solver_args = copy.deepcopy(self.model_config)
        base_solver_args["max_tool_calls"] = {
            "execute_code": self.scaffold_config["base_solver"].get("max_code_executions", 0),
            "query_knowledge": self.scaffold_config["base_solver"].get("max_knowledge_queries", 0),
        }
        base_solver_args["tools"] = [
            (execute_code, self.tool_specs["execute_code"]),
            (query_knowledge, self.tool_specs["query_knowledge"])
        ]
        self.base_solver_client = APIClient(**base_solver_args)

        # Explorer
        self.explorer_config = self.scaffold_config["explorer"]
        explorer_args = copy.deepcopy(self.model_config)
        explorer_args["max_tool_calls"] = {
            "execute_code": self.explorer_config.get("max_code_executions", 0),
            "query_knowledge": self.explorer_config.get("max_knowledge_queries", 0),
        }
        explorer_args["tools"] = [
            (execute_code, self.tool_specs["execute_code"]),
            (query_knowledge, self.tool_specs["query_knowledge"])
        ]
        self.explorer_client = APIClient(**explorer_args)

        # Workers
        self.direction_zero = self.scaffold_config["direction_zero"]
        worker_args = copy.deepcopy(self.model_config)
        worker_args["max_tool_calls"] = {
            "execute_code": self.scaffold_config["worker"].get("max_code_executions", 0),
            "execute_code_long": self.scaffold_config["worker"].get("max_long_code_executions", 0),
            "submit_answer": self.scaffold_config["worker"].get("max_answer_submissions", 0),
            "query_knowledge": self.scaffold_config["worker"].get("max_knowledge_queries", 0),
        }
        execute_code_long_spec = copy.deepcopy(self.tool_specs["execute_code"])
        execute_code_long_spec["function"]["name"] = "execute_code_long"
        worker_args["tools"] = [(execute_code, self.tool_specs["execute_code"])]
        worker_args["tools"].append((execute_code_long, execute_code_long_spec))
        worker_args["tools"].append((submit_answer, self.tool_specs["submit_answer"]))
        worker_args["tools"].append((query_knowledge, self.tool_specs["query_knowledge"]))
        self.worker_args = worker_args
        self.worker_clients = []
        for _ in range(self.scaffold_config["num_workers"] + 1):
            self.worker_clients.append(APIClient(**worker_args))
        self.num_optimization_attempts = self.scaffold_config["worker"].get("num_optimization_attempts", 0)

        # Final worker
        self.final_worker_config = self.scaffold_config["final_worker"]
        final_worker_args = copy.deepcopy(self.model_config)
        final_worker_args["max_tool_calls"] = {
            "execute_code": self.final_worker_config.get("max_code_executions", 0),
            "submit_answer": self.final_worker_config.get("max_answer_submissions", 0),
        }
        final_worker_args["tools"] =[
            (execute_code, self.tool_specs["execute_code"]),
            (submit_answer, self.tool_specs["submit_answer"])
        ]
        self.final_worker_client = APIClient(**final_worker_args)

    def _convo_solved_it(self, convo: list) -> bool:
        """
        Check if the conversation contains a boxed answer and verify it.
        """
        try:
            response = convo[-1]["content"]
            # Be lenient about this: check the final boxed
            # if "### Final Answer ###" not in response:
            #    return False
            pattern = r"(boxed|fbox)\{((?:[^{}]|\{(?2)\})*)\}"
            matches = list(regex.finditer(pattern, response))
            if not matches:
                return False
            answer = matches[-1].group(2)
            logger.info(f"[{self.bi}] Found a boxed answer: {answer}, submitting for verification.")
            verdict = submit_answer(self.euler_problem_idx, answer)
            if verdict == "CORRECT":
                logger.info(f"[{self.bi}] Found and verified the correct answer: {answer}")
                return True
            else:
                logger.info(f"[{self.bi}] Submitted answer {answer} was incorrect.")
                return False
        except Exception as e:
            logger.error(f"[{self.bi}] Error while checking/verifying the answer: {e}")
            return False
        
    def _stop_workers(self):
        with self._lock:
            if not self.stop_workers:
                self.stop_workers = True
                for client in self.worker_clients:
                    client.terminate()

    def _create_workers_formatting(self):
        string = """### Exploration Report ###\n{{Any insights or observations you made during your exploration.}}"""
        for i in range(self.scaffold_config["num_workers"]):
            string += f"\n\n### Possible Direction {i + 1} ###\n{{{{A detailed description of direction {i + 1} to explore further.}}}}"
        return string
    
    def _used_submit_answer(self, convo: list) -> bool:
        """
        Check if the conversation has used the submit_answer tool.
        """
        for message in convo:
            if "submit_answer" in message.get("tool_name", ""):
                return True
        return False

    @override
    def solve(self, stmt: str) -> SolverResponse:
        """
        Solves a single problem statement.

        Args:
            stmt (str): A problem statement as text.

        Returns:
            SolverResponse: A SolverResponse object (see BaseAgent._end_run).
        """
        self._start_run(stmt)
        self._load_checkpoint_if_exists()  # Will prefill history with some steps, those we can skip

        #################### Base Solver ##################
        if self._history_has_step("base_solver"):
            logger.debug(f"[{self.bi}] Skipping base_solver step from checkpoint.")
            convo = self._get_convo_from_history("base_solver")
        else:
            logger.debug(f"[{self.bi}] Starting the base solver.")
            sysprompt = self.scaffold_config["base_solver"]["sysprompt"].format(summaries_compressed=self.summaries_compressed)
            prompt = self.scaffold_config["base_solver"]["prompt"].format(
                problem_statement=stmt,
            )
            convo = [
                {"role": "developer", "content": sysprompt},
                {"role": "user", "content": prompt},
            ]
            convo = self._query(self.base_solver_client, convo)
            self._add_history(step="base_solver", timestep=1, conversation=convo)
            self._save_checkpoint()
            logger.debug(f"[{self.bi}] Base solver finished.")
        
        if self._convo_solved_it(convo):
            logger.info(f"[{self.bi}] Base solver found the correct answer.")
            return self._end_run(convo)


        #################### Explorer ####################
        regex_pattern = r"(?i)###\s*(exploration\s*report|possible\s+direction\s+\d+)\s*###"
        if self._history_has_step("explorer"):
            logger.debug(f"[{self.bi}] Skipping explorer step from checkpoint.")
            convo = self._get_convo_from_history("explorer")
            sections = re.split(regex_pattern, convo[-1]["content"])[1:]
            if len(sections) % 2 != 0 or "exploration" not in sections[0].strip().lower():
                logger.warning(f"[{self.bi}] Explorer did not provide the expected format with directions.")
                sections = []
        else:
            logger.debug(f"[{self.bi}] Starting the explorer.")
            sysprompt = self.explorer_config["sysprompt"].format(summaries_compressed=self.summaries_compressed, 
                                                                 workers_formatting=self._create_workers_formatting(), 
                                                                 num_workers=self.scaffold_config["num_workers"])
            prompt = self.explorer_config["prompt"].format(problem_id=self.euler_problem_idx, problem_statement=stmt)
            convo = [
                {"role": "developer", "content": sysprompt},
                {"role": "user", "content": prompt},
            ]
            convo = self._query(self.explorer_client, convo)
            response = convo[-1]["content"]
            sections = re.split(regex_pattern, response)[1:]
            if len(sections) % 2 != 0 or "exploration" not in sections[0].strip().lower():
                logger.warning(f"[{self.bi}] Explorer did not provide the expected format with directions.")
                convo.append({"role": "user", "content": self.explorer_config["reminder_prompt"].format(workers_formatting=self._create_workers_formatting(), 
                                                                                                        num_workers=self.scaffold_config["num_workers"])})
                convo = self._query(self.explorer_client, convo)
                response = convo[-1]["content"]
                sections = re.split(regex_pattern, response)[1:]
                if len(sections) % 2 != 0 or "exploration" not in sections[0].strip().lower():
                    logger.warning(f"[{self.bi}] Explorer STILL did not provide the expected format with directions.")
                    sections = []
            self._add_history(step="explorer", timestep=2, conversation=convo)
            self._save_checkpoint()

        
        logger.debug(f"[{self.bi}] Explorer finished.")

        if len(sections) > 0:
            exploration_report = sections[1].strip()
            directions = [sections[i].strip() for i in range(3, len(sections), 2)]
            directions = [direction for direction in directions if len(direction) > 0 and not direction.startswith("{{")] # Grok 4 fast sometimes adds empty directions
            logger.debug(f"[{self.bi}] Explorer provided a report and directions to explore further.")
        else:
            exploration_report = "No exploration report provided."
            directions = []

        directions.insert(0, self.direction_zero)
        

        #################### Retriever ####################
        if self._history_has_step("retriever"):
            logger.debug(f"[{self.bi}] Skipping retriever step from checkpoint.")
            convo = self._get_convo_from_history("retriever")
        else:
            logger.debug(f"[{self.bi}] Starting the retriever.")
            prompt = self.scaffold_config["retriever"]["prompt"].format(
                problem_statement=stmt, exploration_report=exploration_report, all_summaries=self.summaries
            )
            convo = [{"role": "user", "content": prompt}]
            convo = self._query(self.simple_client, convo)
            self._add_history(step="retriever", timestep=3, conversation=convo)
            self._save_checkpoint()
            logger.debug(f"[{self.bi}] Retriever finished.")

        relevant_summaries = convo[-1]["content"]

        #################### Workers ####################
        self.stop_workers = False
        def run_worker(worker_id):
            """Run a single worker and return its conversation."""
            if self._history_has_step(f"worker{worker_id}"):
                logger.debug(f"[{self.bi}] Skipping worker{worker_id} step from checkpoint.")
                return worker_id, self._get_convo_from_history(f"worker{worker_id}")
            else:
                logger.debug(f"[{self.bi}] Starting worker {worker_id}.")
                sysprompt = self.scaffold_config["worker"]["sysprompt"].format(
                    summaries_compressed=self.summaries_compressed,
                )
                prompt = self.scaffold_config["worker"]["prompt"].format(
                    worker_id=worker_id,
                    problem_id=self.euler_problem_idx,
                    problem_statement=stmt,
                    direction=directions[worker_id],
                    relevant_summaries=relevant_summaries,
                    exploration_report=exploration_report,
                )
                convo = [
                    {"role": "developer", "content": sysprompt},
                    {"role": "user", "content": prompt},
                ]
                while len(self.worker_clients) <= worker_id:
                    self.worker_clients.append(APIClient(**self.worker_args))
                convo = self._query(self.worker_clients[worker_id], convo)
                logger.debug(f"[{self.bi}] Worker {worker_id} finished main loop. Starting optimization.")

                if not self._used_submit_answer(convo) and not self.stop_workers and not self._convo_solved_it(convo):
                    # Reminder to use submit_answer if not used yet
                    reminder_prompt = self.scaffold_config["worker"].get("submit_answer_reminder", None)
                    convo.append({"role": "user", "content": reminder_prompt})
                    convo = self._query(self.worker_clients[worker_id], convo)

                # Check if we are done, if not try to optimize
                for it in range(self.num_optimization_attempts):
                    # Check if we are done?
                    if self.stop_workers or self._convo_solved_it(convo):
                        return worker_id, convo
                    logger.debug(f"[{self.bi}] Worker {worker_id} optimization attempt {it + 1}.")

                    # Otherwise optimize
                    opt_prompt = self.scaffold_config["worker"].get("optimization_prompt", None)
                    convo.append({"role": "user", "content": opt_prompt})
                    convo = self._query(self.worker_clients[worker_id], convo)

                logger.debug(f"[{self.bi}] Worker {worker_id} finished optimization loop. Doing summarization.")

                # If we are still not done summarize takeaways
                if self._convo_solved_it(convo) or self.stop_workers:
                    return worker_id, convo

                summarization_prompt = self.scaffold_config["worker"].get("summarization_prompt", None)
                convo.append({"role": "user", "content": summarization_prompt})
                convo = self._query(self.worker_clients[worker_id], convo, ignore_tool_calls=True)
                logger.debug(f"[{self.bi}] Worker {worker_id} finished summarization.")
                return worker_id, convo

        # Run all workers in parallel
        worker_responses = {}
        solved_convo = None
        with ThreadPoolExecutor(max_workers=None) as executor:
            futures = {executor.submit(run_worker, i): i for i in range(len(directions))}
            for future in as_completed(futures):
                logger.debug(f"[{self.bi}] Worker {futures[future]} future completed.")
                worker_id, convo = future.result()
                if not self._history_has_step(f"worker{worker_id}"):
                    self._add_history(step=f"worker{worker_id}", timestep=4, conversation=convo)
                    self._save_checkpoint()
                # Check if done
                worker_responses[worker_id] = convo[-1]["content"]
                if self.stop_workers:
                    continue
                
                if self._convo_solved_it(convo):
                    self._stop_workers()
                    logger.debug(f"[{self.bi}] Worker {futures[future]} has solution -- ending run.")
                    solved_convo = convo                

        if solved_convo is not None:
            logger.info(f"[{self.bi}] A worker found the correct answer.")
            return self._end_run(solved_convo)

        logger.info(f"[{self.bi}] All workers finished but none found the correct answer.")
        attempts = ""
        for wid in range(len(directions)):
            attempts += f"### Attempt from Worker {wid} ###\n{worker_responses[wid]}\n\n"

        #################### FinalWorker ####################
        # Final worker: take all previous approaches and do a clean attempt. No new knowledge.
        if self._history_has_step("final_worker"):
            logger.debug(f"[{self.bi}] Skipping final_worker step from checkpoint.")
            convo = self._get_convo_from_history("final_worker")
        else:
            logger.debug(f"[{self.bi}] Starting the final_worker.")
            sysprompt = self.scaffold_config["final_worker"]["sysprompt"]
            prompt = self.scaffold_config["final_worker"]["prompt"].format(
                problem_id=self.euler_problem_idx,
                problem_statement=stmt,
                attempts=attempts
            )
            convo = [
                {"role": "developer", "content": sysprompt},
                {"role": "user", "content": prompt},
            ]
            convo = self._query(self.final_worker_client, convo)

            if not self._used_submit_answer(convo) and not self._convo_solved_it(convo):
                # Reminder to use submit_answer if not used yet
                reminder_prompt = self.final_worker_config.get("submit_answer_reminder", None)
                convo.append({"role": "user", "content": reminder_prompt})
                convo = self._query(self.final_worker_client, convo)

            self._add_history(step="final_worker", timestep=5, conversation=convo)
            self._save_checkpoint()
            logger.debug(f"[{self.bi}] Final worker finished.")

        # Check if done
        if self._convo_solved_it(convo):
            return self._end_run(convo)
        else:
            return self._end_run("No one found the correct answer.")
