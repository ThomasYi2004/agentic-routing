from agent_route.load_model_config import load_model_config
from agent_route.request_logger import request_logger
import json

imo_2025_1 = r"""A line in the plane is called \\emph{sunny} if it is not parallel to any of the $x$-axis, the $y$-axis, or the line $x+y=0$.

Let $n \ge 3$ be a given integer. Determine all nonnegative integers $k$ such that there exist $n$ distinct lines in the plane satisfying both of the following:
\begin{itemize}
    \item for all positive integers $a$ and $b$ with $a+b\le n+1$, the point $(a,b)$ lies on at least one of the lines; and
    \item exactly $k$ of the $n$ lines are sunny.
\end{itemize}"""

euler_944 = r"""<p>
Given a set $E$ of positive integers, an element $x$ of $E$ is called an <dfn>element divisor (elevisor)</dfn> of $E$ if $x$ divides <b>another</b> element of $E$.</p>

<p>
The sum of all elevisors of $E$ is denoted $\operatorname{sev}(E)$.<br>
For example, $\operatorname{sev}(\{1, 2, 5, 6\}) = 1 + 2 = 3$.</p>

<p>
Let $S(n)$ be the sum of $\operatorname{sev}(E)$ for all subsets $E$ of $\{1, 2, \dots, n\}$.<br>
You are given $S(10) = 4927$.</p>

<p>
Find $S(10^{14}) \bmod 1234567891$.</p>"""

first_agent = load_model_config("configs/models/agents/gemini-euler-agent.yaml")
second_agent = load_model_config("configs/models/agents/gemini-deepseek-agent.yaml")
normal_solver = load_model_config("configs/models/gemini-3-flash-low.yaml")
# request_logger.set_metadata("gemini-3-flash") # sets directory where logs are saved

# for solver_response in first_agent.solve_batch([euler_944], {0:2}, {0:0}): # runs the problems parallelized
#     # {0:0}, {0:0} maps batch index 0 to problem index 0 and run index 0
#     # this is necessary for running a benchmark with multiple problems and multiple runs per problem
#     # -> allows to save and store results correctly. In this example it is a bit meaningless since we only have one problem and one run.
#     # Problem idx for euler is offset by 942 (so 2 + 942 = 944) for compatibility with the euler benchmark dataset, normally you dont have to do this weird thing.
#     print(solver_response.idx) # batch index, in this case for sure 0
#     print(solver_response.conversation[-1]["content"]) # final answer from the agent
#     print(solver_response.detailed_cost) # detailed cost breakdown
#     # print(solver_response.history) # history of the agent, contains lots of logs of interaction
#     full_response = {
#         "response": solver_response.conversation,
#         "history": solver_response.history,
#         "cost" : solver_response.detailed_cost,
#     }

#     json.dump(full_response, open(f"data/example_1.json", "w"), indent=4)


for solver_response in second_agent.solve_batch([imo_2025_1], {0:0}, {0:0}): # runs the problems parallelized
    print(solver_response.idx) # batch index, in this case for sure 0
    print(solver_response.conversation[-1]["content"]) # final answer from the agent
    print(solver_response.detailed_cost) # detailed cost breakdown
    # print(solver_response.history) # history of the agent, contains lots of logs of interaction
    full_response = {
        "response": solver_response.conversation,
        "history": solver_response.history,
        "cost" : solver_response.detailed_cost,
    }

    json.dump(full_response, open(f"data/example_2.json", "w"), indent=4)

