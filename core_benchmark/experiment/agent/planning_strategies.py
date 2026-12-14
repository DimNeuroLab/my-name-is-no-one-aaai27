import dspy
from dspy.adapters.chat_adapter import ChatAdapter
from dspy.adapters.json_adapter import JSONAdapter

from experiment.task.task import Task
from experiment.agent.results_class import Results
from experiment.experiment_configs import OutputFormat
from experiment.task.task_signatures import SolveSignature, SolveContextSignature


class PlanningStrategy:
    """
    Base class for all planning strategies.

    A strategy controls how the task is presented to the model:
    - Which DSPy signature to use (determines the prompt structure)
    - Whether to include a chain-of-thought reasoning field

    The ChatAdapter from DSPy translates the signature into the exact same
    [[ ## field ## ]] prompt format that DSPy would have used, ensuring results
    are comparable across all models.
    """

    def _get_signature(self, output_format: OutputFormat):
        if output_format == OutputFormat.IDS_AND_AVAILABLE_ACTIONS:
            return SolveContextSignature
        return SolveSignature

    def build_messages(self, task: Task, output_format: OutputFormat) -> list[dict]:
        """Format the task into chat messages using DSPy's ChatAdapter prompt format."""
        return ChatAdapter().format(
            signature=self._get_signature(output_format),
            demos=[],
            inputs={
                "task_description": task.task_description,
                "graph_definition": task.graph_description,
            },
        )

    def parse_response(self, content: str, output_format: OutputFormat) -> Results | None:
        """Parse the model's response. Returns None if the model didn't follow the expected format."""
        try:
            fields = ChatAdapter().parse(self._get_signature(output_format), content)
            return Results(path=fields["solution_path"], reasoning=fields.get("reasoning", ""))
        except Exception:
            return None

    def build_json_messages(self, task: Task, output_format: OutputFormat) -> list[dict]:
        """Format the task using DSPy's JSONAdapter prompt (asks for a JSON object).

        This mirrors the fallback DSPy itself performs in ChatAdapter.__call__ when
        the [[ ## field ## ]] format fails to parse: weaker models follow "return a
        JSON object" far more reliably than the terse field markers.
        """
        return JSONAdapter().format(
            signature=self._get_signature(output_format),
            demos=[],
            inputs={
                "task_description": task.task_description,
                "graph_definition": task.graph_description,
            },
        )

    def parse_json_response(self, content: str, output_format: OutputFormat) -> Results | None:
        """Parse a JSON-mode response using DSPy's JSONAdapter (json_repair based)."""
        try:
            fields = JSONAdapter().parse(self._get_signature(output_format), content)
            return Results(path=fields["solution_path"], reasoning=fields.get("reasoning", ""))
        except Exception:
            return None


class PredictStrategy(PlanningStrategy):
    """Prompts the model to directly predict the solution path, no explicit reasoning."""
    pass


class CoTStrategy(PlanningStrategy):
    """Prompts the model to reason step by step before producing the solution path."""

    def _get_signature(self, output_format: OutputFormat):
        base_signature = super()._get_signature(output_format)
        return base_signature.prepend(
            name="reasoning",
            field=dspy.OutputField(
                prefix="Reasoning: Let's think step by step in order to",
                desc="${reasoning}",
            ),
            type_=str,
        )
