import json
from agent_route.agents.select_models import KBEntry
from agent_route.load_model_config import load_model_config

from datasets import load_dataset
import numpy as np


solver = load_model_config("configs/models/agents/dmv-agent.yaml")

p1 = r"""A line in the plane is called \\emph{sunny} if it is not parallel to any of the $x$-axis, the $y$-axis, or the line $x+y=0$.

Let $n \ge 3$ be a given integer. Determine all nonnegative integers $k$ such that there exist $n$ distinct lines in the plane satisfying both of the following:
\begin{itemize}
    \item for all positive integers $a$ and $b$ with $a+b\le n+1$, the point $(a,b)$ lies on at least one of the lines; and
    \item exactly $k$ of the $n$ lines are sunny.
\end{itemize}"""

p1 = "How many solutions does the equation x^2 - 5x + 6 = 0 have?"

for solver_response in solver.solve_batch([p1], {0:0}, {0:0}):

    print(solver_response.conversation)