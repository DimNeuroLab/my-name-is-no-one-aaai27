import os
from datetime import datetime

from experiment.experiment_configs import PROJECT_ROOT
from experiment.experiment_utils import ExperimentVariation


class Logger:
    def __init__(self, filename: str = "experiment_failure.log") -> None:
        self.log_path = os.path.join(PROJECT_ROOT, "results", filename)
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)

    def log(self, kind: str, message: str) -> None:
        ts = datetime.utcnow().isoformat()
        with open(self.log_path, "a") as lf:
            lf.write(f"[{ts}] [{kind}] {message}\n")

    def variation(self, idx: int | None, exp_var: ExperimentVariation, details: str) -> None:
        strategy_name = getattr(exp_var.strategy, "__name__", str(exp_var.strategy))
        msg = (
            f"row={idx} | model={exp_var.model.model} | strategy={strategy_name} | "
            f"task_desc_id={getattr(exp_var, 'task_desc_id', 'unknown')} | details: {details}"
        )
        self.log("VARIATION_ERROR", msg)

    def analysis(self, exp_var: ExperimentVariation, details: str) -> None:
        strategy_name = getattr(exp_var.strategy, "__name__", str(exp_var.strategy))
        msg = (
            f"model={exp_var.model.model} | strategy={strategy_name} | "
            f"graph_naming={exp_var.graph_naming} | graph_description_order={exp_var.graph_description_order} | "
            f"output_format={getattr(exp_var, 'output_format', 'unknown')} | details: {details}"
        )
        self.log("ANALYSIS_ERROR", msg)
