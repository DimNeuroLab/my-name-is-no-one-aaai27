from typing import List

def path_until_first_backtrack(path: List[int]) -> List[int]:
    seen = set()
    for i, node in enumerate(path):
        if node in seen:
            # stop at first repeated node
            return path[:i]
        seen.add(node)
    return path  # no backtrack found