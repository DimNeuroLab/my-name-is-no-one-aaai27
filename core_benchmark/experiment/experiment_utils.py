import os
from typing import Optional, List
from datetime import datetime
from dataclasses import dataclass, field
from itertools import product

from experiment.experiment_configs import *
from experiment.agent.planning_strategies import *

@dataclass
class ModelConfig:
    model: Model

    api_key: str
    temperature: float = 0.1
    base_url: Optional[str] = None
    cache=False
    max_tokens: int = 5000
    reasoning_effort: Optional[str] = None
    chat_template_kwargs: Optional[dict] = None
    timeout_seconds: Optional[int] = None
    num_retries: int = 0

    @property
    def effective_base_url(self) -> str:
        """The OpenAI-compatible base URL for this model (without trailing slash)."""
        if self.base_url:
            return self.base_url.rstrip("/")
        model_name = str(self.model)
        if model_name.startswith("gemini-"):
            return "https://generativelanguage.googleapis.com/v1beta/openai"
        return "https://api.openai.com/v1"
    def get_model_info(self) -> dict:
        return {
            "model": self.model,
            "temperature": self.temperature,
            "cache": self.cache,
            "max_tokens": self.max_tokens
        }

@dataclass
class ExperimentVariation:

    model: ModelConfig | Model
    strategy: PlanningStrategy = PredictStrategy

    graph_naming: GraphNaming = GraphNaming.RANDOM_NAMING
    graph_description_order: GraphDescriptionOrder = GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES
    task_desc_id: TaskDescriptionID = TaskDescriptionID.ZERO

    output_format: OutputFormat = OutputFormat.IDS
    trial_ids: list[str] = None


    input_map_dir: str = field(init=False)
    results_path: Optional[str] = field(default=None)
    analysis_path: Optional[str] = field(default=None)

    def __post_init__(self):
        """Generate input map directory and output file if not provided manually."""

        self.input_map_dir = os.path.join(
            PROJECT_ROOT,
            "experiment",
            "task",
            "thinkahead_maps",
            "exp_maps",
            self.graph_naming.value,
            self.graph_description_order.value,
        )

        # Generate output_file if not provided
        if self.results_path is None:
            self.results_path = self._get_results_path()

        if self.analysis_path is None:
            self.analysis_path = self._get_analysis_path()
        

    def _get_results_path(self, base_name: str = "results") -> str:

        if self.model != Model.SUBJECTS:
            output_dir = os.path.join(
                PROJECT_ROOT,
                "results",
                self.model.model if isinstance(self.model, ModelConfig) else self.model.value,
                self.strategy.__name__,
                self.graph_naming.value,
                self.graph_description_order.value,
                self.output_format.value,
                self.task_desc_id.value
            )
        else:
            output_dir = os.path.join(PROJECT_ROOT, "results", self.model.value)

        if self.trial_ids: # If used for experiment
            os.makedirs(output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            return os.path.join(output_dir, f"{base_name}_{timestamp}.csv")
        else: # If used for analysis
            return os.path.join(output_dir, f"{base_name}.csv")
    
    def _get_analysis_path(self) -> str:
        analysis_path = os.path.join(os.path.dirname(self.results_path), f"path_analysis_{os.path.basename(self.results_path)}")
        return analysis_path


@dataclass
class ExperimentVariations:
    models: list[ModelConfig]
    strategies: list[PlanningStrategy]

    graph_namings: list[GraphNaming] = field(
        default_factory=lambda: [GraphNaming.RANDOM_NAMING]
    )
    graph_description_orders: list[GraphDescriptionOrder] = field(
        default_factory=lambda: [GraphDescriptionOrder.SORTED_NODES_SORTED_EDGES]
    )
    output_formats: list[OutputFormat] = field(
        default_factory=lambda: [OutputFormat.IDS]
    )
    task_desc_ids: list[TaskDescriptionID] = field(
        default_factory=lambda: [TaskDescriptionID.ZERO]
    )
    trial_ids: list[str] =  None


    def get_variations(self) -> List[ExperimentVariation]:

        variations = []
        for model, strategy, graph_naming, graph_description_order, output_format, task_desc_id in product(
            self.models,
            self.strategies,
            self.graph_namings,
            self.graph_description_orders,
            self.output_formats,
            self.task_desc_ids
        ):
            variation = ExperimentVariation(
                model=model,
                strategy=strategy,
                graph_naming=graph_naming,
                graph_description_order=graph_description_order,
                output_format=output_format,
                task_desc_id=task_desc_id,
                trial_ids=self.trial_ids
            )
            variations.append(variation)
        return variations
    
