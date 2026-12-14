from typing import Any
from dataclasses import dataclass, asdict

@dataclass
class Results:
  path: Any
  reasoning: str
  finish_reason: str | None = None  # e.g. "stop", "length"; "length" == truncated before an answer

  def to_json(self):
    return asdict(self)