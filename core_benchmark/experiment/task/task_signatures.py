import dspy
from typing import Any, Union, List

class BaseSolveSignature(dspy.Signature):
    """
    You are a planning agent. Solve the given task using the provided graph.
    """
    
    task_description = dspy.InputField(
        desc="The description of the task."
    )
    
    graph_definition = dspy.InputField(
        desc="The definition of the graph."
    )

class SolveSignature(BaseSolveSignature):
    solution_path: Union[List[int], List[str]] = dspy.OutputField(
        desc="The final valid path as a list of visited node IDs. A path, following the task rules, must be returned in any case."
    )

class SolveContextSignature(BaseSolveSignature):
    solution_path: dict[int, list[int]] = dspy.OutputField(desc=(
        "The final planned path as a dictionary mapping each visited node ID to its valid connections at that step. "
        "The order of keys represents the traversal order. "
        "A valid path structure must be returned in any case."
        "\n\nFormat: {node_id: [valid_next_node_id, ...], ...}"
    ))

# class AvailableActionsSignature(dspy.Signature):
#     task: str = dspy.InputField(desc="Description of the task to be solved.")
#     graph: str = dspy.InputField(desc="Graph definition.")
#     path_history: str = dspy.InputField(desc="Comma-separated list of visited nodes so far.")
#     current_node: str = dspy.InputField(desc="Current node identifier.")
#     actions: list[str] = dspy.OutputField(desc="List of valid next node IDs to move to.")
    

# class ChooseNextActionSignature(dspy.Signature):
#     task: str = dspy.InputField(desc="Description of the task to be solved.")
#     graph: str = dspy.InputField(desc="Graph definition.")
#     path_history: str = dspy.InputField(desc="Comma-separated list of visited nodes so far.")
#     available_actions: list[str] = dspy.InputField(desc="Next nodes that can be chosen.")
#     next_action: str = dspy.OutputField(desc="Chosen next node to visit.")