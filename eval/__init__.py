"""TokenHawk's offline evaluation toolkit.

This package is deliberately isolated from the runtime agent.  Gold answers and
rubrics live here so they can never become a hidden-answer lookup path in the
submission container.
"""

from .batches import EvalBatch, sample_batch
from .fixtures import load_organizer_retired_tasks
from .generators import FAMILY_IDS_BY_SPLIT, generate_objective_bank
from .grading import AssessmentKind, BatchScore, ScoreResult, Verdict, grade_answer, grade_batch
from .schema import (
    CodeRequirement,
    CodeTest,
    ConceptRequirement,
    DatasetSplit,
    EntityRequirement,
    EvalTask,
    FormatRequirement,
    NumberRequirement,
    Rubric,
    TaskCategory,
)

__all__ = [
    "BatchScore",
    "AssessmentKind",
    "CodeRequirement",
    "CodeTest",
    "ConceptRequirement",
    "DatasetSplit",
    "EntityRequirement",
    "EvalBatch",
    "EvalTask",
    "FAMILY_IDS_BY_SPLIT",
    "FormatRequirement",
    "NumberRequirement",
    "Rubric",
    "ScoreResult",
    "TaskCategory",
    "Verdict",
    "generate_objective_bank",
    "grade_answer",
    "grade_batch",
    "load_organizer_retired_tasks",
    "sample_batch",
]
