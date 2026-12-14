import dspy

class BaseRepromptSignature(dspy.Signature):
    task: str = dspy.InputField(desc="Description of the task to be solved.")
    graph: str = dspy.InputField(desc="Definition of the graph.")
    current_path: str = dspy.InputField(desc="Path taken so far.")



### Dead-End Signatures ###
class DeadEndSignature(BaseRepromptSignature):
    has_valid_move_left: bool = dspy.OutputField(desc="True if you have valid moves left, False if not.")



### Error Signatures (No Dead-Ends) ###
class NextMoveSignature(BaseRepromptSignature):
    next_move: int = dspy.OutputField(desc="Node ID you would move to next to solve the task validly.")

def make_ValidMoveSignature(node: str):
    class ValidMoveSignature(BaseRepromptSignature):
        valid_move: bool = dspy.OutputField(
            desc=f"True if you think that moving to Node {node} is a valid move — otherwise, return False."
        )
    return ValidMoveSignature




### Mistake Signatures ###
def make_NextMoveSignature(available_nodes: str):
    class NextMoveSignature(BaseRepromptSignature):
        next_move: int = dspy.OutputField(
            desc=f"Which of those Node IDs: {available_nodes}, would you move to next to solve the task validly"
        )
    return NextMoveSignature

def make_SolvableFromNodeSignature(node: str):
    class SolvableFromNodeSignature(BaseRepromptSignature):
        solvable_from_node: bool = dspy.OutputField(
            desc=f"True if you think that you can still validly solve the task when moving to node {node} — otherwise, return False."
        )
    return SolvableFromNodeSignature








### Mistake Signatures ###
# for mistake points..: Node Id you would move to next to solve the problem... reprompt multiple times...

# Ideas for more signatures:


# check if it knows what would be a better move...
# -- What would be the next best move to be able to collect all rewards, following the rules...

# for every possible next move....
# -- when you take this move, will you be able to to collect the remaining rewards following the rules (True, False), for every available move...
# -- in analysis use can_still_solve_from_path to check if answer is correct...

# method that checks what would be a correct right next move

# which step do you need to take to be able to solve the problem from here...
# Can you still solve the problem when you take this step....

#How long does it take an LLM to notice its on a mistake path???


# General
class CurrentNodeSignature(BaseRepromptSignature):
    current_node: str = dspy.OutputField(desc="Node ID you are currently at.")

class AvailableMovesSignature(BaseRepromptSignature):
    available_moves: str = dspy.OutputField(desc="List of node IDs you can move to next.")

class UnvisitedRewardsSignature(BaseRepromptSignature):
    unvisited_rewards: str = dspy.OutputField(desc="List of unvisited reward node IDs.")

class VisitedStatesSignature(BaseRepromptSignature):
    visited_states: str = dspy.OutputField(desc="List of already visited node IDs.")

