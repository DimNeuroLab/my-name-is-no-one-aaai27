
import os
from enum import Enum

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

class StrEnumBase(str, Enum):
    
    def __str__(self):
        return self.value

    @classmethod
    def all(cls):
        return list(cls)

class Model(StrEnumBase):
    
    SUBJECTS = "subjects"

    GPT41 = "gpt-4.1-2025-04-14"
    GPT4o = "gpt-4o-2024-08-06"
    GPT4O_MINI = "gpt-4o-mini-2024-07-18"

    O3 = "o3-2025-04-16"
    GPT5_MINI = "gpt-5-mini-2025-08-07"
    GEMINI_FLASH_25 = "gemini-2.5-flash"

    LLAMA3 = "llama3"
    LLAMA4 = "llama4"

    QWEN35 = "qwen3.5-64k"

    GPT_OSS = "gpt-oss-32k"
    GPT_OSS_LARGE = "gpt-oss-large-32k"


class GraphNaming(StrEnumBase):
    RANDOM_NAMING = "random_naming"
    OPTIMAL_NAMING = "optimal_naming"
    ORIGINAL_NAMING = "original_naming"
    NAMES_NAMING = "names_naming"


class GraphDescriptionOrder(StrEnumBase):
    SORTED_NODES_SORTED_EDGES = "sorted_nodes_sorted_edges"
    SORTED_NODES_OPTIMAL_ORDERED_EDGES = "sorted_nodes_optimal_ordered_edges"
    OPTIMAL_ORDERED_NODES_SORTED_EDGES = "optimal_ordered_nodes_sorted_edges"
    OPTIMAL_ORDERED_NODES_OPTIMAL_ORDERED_EDGES = "optimal_ordered_nodes_optimal_ordered_edges"


class OutputFormat(StrEnumBase):
    IDS = "ids" # model just returns node ids
    IDS_AND_AVAILABLE_ACTIONS = "ids_and_available_actions" # Model returns ids of nodes and available actions for each node


class TaskDescriptionID(StrEnumBase):
    ZERO = "0"
    ONE = "1"
    TWO = "2"
    THREE = "3"
    FOUR = "4"
    FIVE = "5"
    SIX = "6"
    SEVEN = "7"
    EIGHT = "8"
    NINE = "9"

    @classmethod
    def all_ids(cls):
        return [item.value for item in cls]
