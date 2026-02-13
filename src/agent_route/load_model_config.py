import yaml
from .agents import PureModelSolver, AgentPool
import os

def load_model_config(config_path: str) -> dict:
    """
    Loads a model configuration from a YAML file.

    Args:
        config_path (str): The path to the YAML configuration file.
    Returns:

        dict: The loaded model configuration.
    """
    with open(config_path, "r") as f:
        model_config = yaml.safe_load(f)
    if model_config.get("type") == "agent":
        scaffold_config_path = os.path.join("configs", model_config["scaffold_config"] + ".yaml")
        with open(scaffold_config_path, "r") as f:
            scaffold_config = yaml.safe_load(f)

        model_config_path = os.path.join("configs", model_config["model_config"] + ".yaml")
        with open(model_config_path, "r") as f:
            actual_model_config = yaml.safe_load(f)
        
        if "other_params" in model_config:
            actual_model_config.pop("other_params")

        solver_config = {
            "human_readable_id": model_config["human_readable_id"],
            "type": "agent",
            "model_config": actual_model_config,
            "scaffold_config": scaffold_config,
        }
        agent = AgentPool(solver_config)
    else:
        agent = PureModelSolver(model_config)
    return agent