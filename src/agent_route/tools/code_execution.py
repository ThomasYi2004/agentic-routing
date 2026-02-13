"""This module provides functionality for executing code in a sandboxed environment."""

import time
import os
import io
import tarfile
import docker

from loguru import logger

PY_LIBRARIES = [
    "pandas",
    "numpy",
    "scikit-learn",
    "sympy",
    "gmpy2",
]


def execute_code_long(code, lang):
    return execute_code(code, lang, exec_timeout=60 * 30)  # 30 minutes

def run_code(code, lang, code_runner, exec_timeout=120):
    if lang == "python":
        output = code_runner.execute_python_code(code, exec_timeout)
    elif lang == "cpp":
        output = code_runner.execute_cpp_code(code, exec_timeout)
    else:
        output = {
            "stdout": "",
            "stderr": f"Error: Unsupported language '{lang}'. Supported languages are 'python' and 'cpp'.",
            "time": 0,
        }
    code_runner.terminate()
    return output

def execute_code(code, lang, exec_timeout=120):
    """Executes code in a sandboxed environment and returns the output.

    Args:
        code (str): The code to execute.
        lang (str): The language of the code. Can be "python" or "cpp".

    Returns:
        str: The output of the code execution, including stdout, stderr, and execution time.
    """
    code_runner = DockerCodeRunner()
    output = run_code(code, lang, code_runner, exec_timeout)

    if len(output["stdout"]) > 10000:
        output["stdout"] = output["stdout"][:10000] + "\n...<truncated>\n"
    if len(output["stderr"]) > 10000:
        output["stderr"] = output["stderr"][:10000] + "\n...<truncated>\n"
    if output["time"] > exec_timeout:
        info = f"\n\nExecution time exceeded the timeout of {exec_timeout} seconds."
    else:
        info = f"\n\nExecution time: {output['time']} seconds."
    return "stdout:\n" + output["stdout"] + "\nstderr:\n" + output["stderr"] + "\n" + info

class DockerCodeRunner:
    """Run Python/C++ code in a Docker container (minimal and clean)."""

    def __init__(self, image_name="agent-docker", cpus=1, memory=1):
        self.image_name = image_name
        self.cpus = cpus
        self.memory = memory
        self.docker = docker.from_env()

    # ---- helpers ----

    def _start(self):
        return self.docker.containers.run(
            self.image_name,
            command="sleep infinity",
            detach=True,
            tty=True,
            cpu_count=self.cpus,
            mem_limit=f"{self.memory}g",
        )

    @staticmethod
    def _put_text(container, path, content):
        folder = "/".join(path.split("/")[:-1]) or "/tmp"
        name = path.split("/")[-1]
        data = content.encode()

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w") as tar:
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
        buf.seek(0)

        container.exec_run(f"mkdir -p {folder}")
        container.put_archive(folder, buf.read())

    @staticmethod
    def _exec(container, cmd, exec_timeout):
        t0 = time.time()
        code, (out, err) = container.exec_run(cmd, demux=True)
        t1 = time.time() + 0.01
        stdout = (out or b"").decode()
        stderr = (err or b"").decode()
        if code == 124:  # timeout exit code
            stderr += f"\n\nError: Execution time exceeded the timeout of {exec_timeout} seconds."
        return {
            "exit_code": code,
            "stdout": stdout,
            "stderr": stderr,
            "time": t1 - t0,
        }

    # ---- public API ----

    def execute_python_code(self, code, exec_timeout):
        c = self._start()
        try:
            self._put_text(c, "/tmp/main.py", code)
            # use Linux timeout
            cmd = f"timeout {exec_timeout}s python3 /tmp/main.py"
            return self._exec(c, cmd, exec_timeout)
        finally:
            c.stop()
            c.remove()

    def execute_cpp_code(self, code, exec_timeout):
        c = self._start()
        try:
            self._put_text(c, "/tmp/main.cpp", code)
            cmd = (
                f"bash -lc 'g++ -std=c++17 /tmp/main.cpp -o /tmp/a.out && "
                f"timeout {exec_timeout}s /tmp/a.out'"
            )
            return self._exec(c, cmd, exec_timeout)
        finally:
            c.stop()
            c.remove()

    def terminate(self):
        pass
