from __future__ import annotations

import json
import os
import re
import ast
from typing import Any, List, Optional
from experiment.experiment_configs import PROJECT_ROOT

def parse_int(value: Any) -> Optional[int]:
    """Parse an integer from int or simple string; falls back to first integer token in the string."""
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        s = value.strip()
        try:
            return int(s)
        except Exception:
            m = re.search(r"-?\d+", s)
            return int(m.group(0)) if m else None
    return None


from typing import Any, List, Optional

import json
import ast
from typing import Any, List, Optional

import json
import ast
from typing import Any, List, Optional

def parse_path(value: Any) -> Optional[List[int]]:
    """Parse a list of integers from list input, JSON/Python list strings,
    or comma-separated formats (including trailing commas)."""

    # --- Already a real Python list ---
    if isinstance(value, list):
        try:
            return [int(v) for v in value]
        except Exception:
            return None

    # --- Strings only from here ---
    if isinstance(value, str):
        s = value.strip()

        # --- Try JSON list ---
        try:
            parsed = json.loads(s)
            if isinstance(parsed, list):
                return [int(x) for x in parsed]
        except Exception:
            pass

        # --- Try Python literal list ---
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, list):
                return [int(x) for x in parsed]
        except Exception:
            pass

        # --- Try comma-separated list ---
        parts = [p.strip() for p in s.split(",")]

        # Remove empty entries such as from trailing/extra commas
        parts = [p for p in parts if p]

        if not parts:
            return None

        try:
            return [int(p) for p in parts]
        except ValueError:
            return None

    # --- Anything else → reject ---
    return None






def str_to_int_list(s):
    if isinstance(s, str):
        try:
            # Handles both "[1, 2, 3]" and "1,2,3"
            return [int(i) for i in ast.literal_eval(s)] if s.strip().startswith("[") else [int(i) for i in s.split(",") if i.strip()]
        except Exception as e:
            print(f"Could not parse: {s}")
            return []
    elif isinstance(s, list):
        return s
    else:
        return []
    

def parse_dict(value: Any) -> Optional[dict]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        s = value.strip()
        # Try JSON
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        # Try Python literal
        try:
            parsed = ast.literal_eval(s)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
        # Fallback: try to extract key-value pairs of simple form a:b, comma-separated
        try:
            items = [item.split(":", 1) for item in s.split(",") if ":" in item]
            return {ast.literal_eval(k.strip()): ast.literal_eval(v.strip()) for k, v in items}
        except Exception:
            pass
    return None

name_to_node_id_mapping = os.path.join(PROJECT_ROOT,'experiment', 'task', 'thinkahead_maps',  "name_to_node_id_mapping.json")

def parse_name_path(value: Any, mapping_path: str = name_to_node_id_mapping) -> Optional[List[int]]:
    """
    Convert a string of comma-separated names, bracketed list, or a list of names
    into a list of corresponding node IDs.
    """
    # Normalize input to a list of names
    if isinstance(value, list):
        names = [str(v).strip() for v in value if v]
    elif isinstance(value, str):
        s = value.strip()
        # Remove surrounding brackets if present
        if s.startswith("[") and s.endswith("]"):
            s = s[1:-1].strip()
        # Split by commas and strip whitespace/quotes
        names = [n.strip().strip("'\"") for n in s.split(",") if n.strip()]
    else:
        return None

    # Load mapping
    try:
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
    except Exception as e:
        print(f"Error loading mapping: {e}")
        return None

    # Convert names to numbers
    path = []
    for n in names:
        if n in mapping:
            path.append(int(mapping[n]))
        else:
            print(f"Unknown name: {n}")
            return None

    return path


import json
import ast
from typing import Any, Optional, Dict

def parse_name_dict(
    value: Any,
    mapping_path: str = "inputs/name_to_node_id_mapping.json"
) -> Optional[Dict]:

    # Step 1: Normalize value to a dict
    parsed_dict = None
    if isinstance(value, dict):
        parsed_dict = value
    elif isinstance(value, str):
        s = value.strip()
        # Try JSON
        try:
            parsed = json.loads(s)
            if isinstance(parsed, dict):
                parsed_dict = parsed
        except Exception:
            pass
        # Try Python literal
        if parsed_dict is None:
            try:
                parsed = ast.literal_eval(s)
                if isinstance(parsed, dict):
                    parsed_dict = parsed
            except Exception:
                pass
        # Fallback simple key:value pairs "a:1, b:2"
        if parsed_dict is None:
            try:
                items = [item.split(":", 1) for item in s.split(",") if ":" in item]
                parsed_dict = {k.strip(): v.strip() for k, v in items}
            except Exception:
                return None
    else:
        return None

    if parsed_dict is None:
        return None

    # Step 2: Load mapping
    try:
        with open(mapping_path, "r", encoding="utf-8") as f:
            mapping = json.load(f)
    except Exception as e:
        print(f"Error loading mapping: {e}")
        return None

    # Step 3: Convert names in dict to node IDs
    result = {}
    for k, v in parsed_dict.items():
        try:
            new_k = int(mapping[k]) if k in mapping else k
            new_v = int(mapping[v]) if v in mapping else v
            result[new_k] = new_v
        except Exception as e:
            print(f"Error mapping {k}:{v} -> {e}")
            return None

    return result
