"""Label-embedding geometry analysis for the trace-intervention archive.

Tests whether the Names-versus-Numeric planning penalty tracks the *embedding
geometry of the label assignment* rather than the label class as a category.

Note: the original framing of this analysis
(regress outcomes on the dispersion of each graph's label set) is not viable in
this archive, because label sets are nested subsets of one fixed 48-name pool
selected purely by node count. This package implements the viable version,
which conditions on structural role instead.
"""

__all__ = ["extract", "embed", "features", "stats"]
