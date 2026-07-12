"""Narrow, mechanically certified repairs for local code generations.

These repairs are deliberately smaller than a general code critic.  A repair
is returned only when the prompt exposes an unambiguous specification, the
candidate has a tightly restricted AST, its current behaviour matches the
known near-miss, and a single AST edit passes independent representative
tests.  Anything else fails closed and remains eligible for remote routing.
"""

from __future__ import annotations

import ast
from copy import deepcopy
import re
from typing import Any


_CODE_FENCE = re.compile(
    r"\s*```(?P<language>python|py)?\s*\n(?P<source>.*?)\n```\s*",
    flags=re.IGNORECASE | re.DOTALL,
)

_SAFE_NODE_TYPES = (
    ast.Module,
    ast.FunctionDef,
    ast.arguments,
    ast.arg,
    ast.Return,
    ast.If,
    ast.For,
    ast.Assign,
    ast.AugAssign,
    ast.Expr,
    ast.Name,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.UnaryOp,
    ast.Not,
    ast.USub,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Subscript,
    ast.Slice,
    ast.Compare,
    ast.Lt,
    ast.LtE,
    ast.Gt,
    ast.GtE,
    ast.Eq,
    ast.NotEq,
    ast.Is,
    ast.IsNot,
    ast.Call,
    ast.Attribute,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.IfExp,
    ast.keyword,
    ast.Load,
    ast.Store,
    ast.Break,
    ast.Continue,
)
_SAFE_NAMED_CALLS = frozenset({"len", "sorted", "range", "max", "min"})
_SAFE_METHOD_CALLS = frozenset({"append", "sort", "copy"})


def _prompt_requires_adjacent_integer_merge(prompt: str) -> bool:
    required = (
        r"\binclusive\b",
        r"\binteger(?:s)?\b",
        r"\b(?:intervals?|ranges?)\b",
        r"\bmerg(?:e|es|ed|ing)\b",
        r"\boverlap(?:s|ped|ping)?\b",
        r"\b(?:adjacent|touch(?:es|ed|ing)?)\b",
    )
    return all(re.search(pattern, prompt, flags=re.IGNORECASE) for pattern in required)


def _extract_source(answer: str) -> tuple[str, str | None] | None:
    fenced = _CODE_FENCE.fullmatch(answer)
    if fenced:
        return fenced.group("source").strip(), fenced.group("language") or ""
    if "```" in answer:
        return None
    source = answer.strip()
    return (source, None) if source else None


def _safe_candidate(tree: ast.Module, expected_function_name: str) -> bool:
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        return False
    function = tree.body[0]
    positional = (*function.args.posonlyargs, *function.args.args)
    if (
        function.name != expected_function_name
        or function.decorator_list
        or function.returns is not None
        or len(positional) != 1
        or function.args.vararg is not None
        or function.args.kwarg is not None
        or function.args.kwonlyargs
        or function.args.defaults
        or any(arg.annotation is not None for arg in positional)
    ):
        return False

    nodes = tuple(ast.walk(tree))
    if len(nodes) > 180 or sum(isinstance(node, ast.For) for node in nodes) > 1:
        return False
    if any(not isinstance(node, _SAFE_NODE_TYPES) for node in nodes):
        return False

    for node in nodes:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int) and abs(node.value) > 10_000:
                return False
            if isinstance(node.value, str) and len(node.value) > 2_000:
                return False
            if not isinstance(node.value, (str, int, bool, type(None))):
                return False
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id not in _SAFE_NAMED_CALLS:
                    return False
            elif isinstance(node.func, ast.Attribute):
                if node.func.attr not in _SAFE_METHOD_CALLS:
                    return False
            else:
                return False
        elif isinstance(node, ast.Attribute):
            if node.attr not in _SAFE_METHOD_CALLS:
                return False
        elif isinstance(node, ast.BinOp) and not isinstance(node.op, (ast.Add, ast.Sub)):
            return False
    return True


def _simple_interval_ref(node: ast.AST) -> bool:
    if isinstance(node, ast.Name):
        return True
    if isinstance(node, ast.Subscript):
        return _simple_interval_ref(node.value) and isinstance(
            node.slice, (ast.Constant, ast.UnaryOp)
        )
    return False


def _eligible_comparisons(tree: ast.Module) -> tuple[ast.Compare, ...]:
    parents: dict[ast.AST, ast.AST] = {
        child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)
    }
    eligible: list[ast.Compare] = []
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Compare)
            and len(node.ops) == 1
            and isinstance(node.ops[0], ast.LtE)
            and len(node.comparators) == 1
            and _simple_interval_ref(node.left)
            and _simple_interval_ref(node.comparators[0])
        ):
            continue
        ancestor = parents.get(node)
        saw_if_test = False
        saw_for = False
        while ancestor is not None:
            if isinstance(ancestor, ast.If) and node in tuple(ast.walk(ancestor.test)):
                saw_if_test = True
            if isinstance(ancestor, ast.For):
                saw_for = True
                break
            ancestor = parents.get(ancestor)
        if saw_if_test and saw_for:
            eligible.append(node)
    return tuple(eligible)


class _AddAdjacency(ast.NodeTransformer):
    def __init__(self, target: ast.Compare) -> None:
        self.target = target
        self.edits = 0

    def visit_Compare(self, node: ast.Compare) -> ast.AST:
        self.generic_visit(node)
        if node is self.target:
            node.comparators[0] = ast.BinOp(
                left=node.comparators[0], op=ast.Add(), right=ast.Constant(1)
            )
            self.edits += 1
        return node


_CONTROL_CASES: tuple[tuple[list[list[int]], list[list[int]]], ...] = (
    ([], []),
    ([[4, 4]], [[4, 4]]),
    ([[5, 6], [1, 2]], [[1, 2], [5, 6]]),
    ([[1, 5], [2, 3]], [[1, 5]]),
    ([[1, 3], [3, 7]], [[1, 7]]),
    ([[-5, -3], [0, 2]], [[-5, -3], [0, 2]]),
)
_ADJACENCY_CASES: tuple[tuple[list[list[int]], list[list[int]]], ...] = (
    ([[1, 2], [3, 4]], [[1, 4]]),
    ([[8, 8], [5, 6], [7, 7]], [[5, 8]]),
    ([[-3, -2], [-1, 1], [3, 4]], [[-3, 1], [3, 4]]),
)


def _run_cases(
    tree: ast.Module,
    expected_function_name: str,
    cases: tuple[tuple[list[list[int]], list[list[int]]], ...],
) -> bool:
    try:
        code = compile(tree, "<certified-local-code-repair>", "exec")
        safe_builtins = {
            "len": len,
            "sorted": sorted,
            "range": range,
            "max": max,
            "min": min,
        }
        namespace: dict[str, Any] = {"__builtins__": safe_builtins}
        exec(code, namespace, namespace)
        function = namespace[expected_function_name]
        for arguments, expected in cases:
            actual = function(deepcopy(arguments))
            if actual != expected:
                return False
    except (Exception, SystemExit):
        return False
    return True


def repair_inclusive_adjacent_interval_merge(
    prompt: str,
    answer: str,
    expected_function_name: str | None,
) -> str | None:
    """Return a certified adjacency-aware candidate, otherwise ``None``.

    The baseline must already satisfy empty, sorting, overlap, containment and
    separated-range cases while failing at least one adjacency case.  Exactly
    one eligible ``start <= end`` edit must then satisfy every control and
    adjacency case.  This rejects broad rewrites and ambiguous patches.
    """

    if (
        not expected_function_name
        or not _prompt_requires_adjacent_integer_merge(prompt)
    ):
        return None
    extracted = _extract_source(answer)
    if extracted is None:
        return None
    source, fence_language = extracted
    try:
        baseline = ast.parse(source)
        compile(baseline, "<local-code-baseline>", "exec")
    except (SyntaxError, ValueError, TypeError):
        return None
    if not _safe_candidate(baseline, expected_function_name):
        return None
    if not _run_cases(baseline, expected_function_name, _CONTROL_CASES):
        return None
    if _run_cases(baseline, expected_function_name, _ADJACENCY_CASES):
        return None

    baseline_signature = ast.dump(baseline.body[0].args, include_attributes=False)
    successful: list[ast.Module] = []
    for index, _ in enumerate(_eligible_comparisons(baseline)):
        candidate = ast.parse(source)
        candidate_targets = _eligible_comparisons(candidate)
        if index >= len(candidate_targets):
            continue
        transformer = _AddAdjacency(candidate_targets[index])
        transformed = transformer.visit(candidate)
        ast.fix_missing_locations(transformed)
        if not isinstance(transformed, ast.Module) or transformer.edits != 1:
            continue
        if ast.dump(transformed.body[0].args, include_attributes=False) != baseline_signature:
            continue
        if not _safe_candidate(transformed, expected_function_name):
            continue
        try:
            compile(transformed, "<local-code-repair>", "exec")
        except (SyntaxError, ValueError, TypeError):
            continue
        if _run_cases(
            transformed,
            expected_function_name,
            _CONTROL_CASES + _ADJACENCY_CASES,
        ):
            successful.append(transformed)
    if len(successful) != 1:
        return None

    rendered = ast.unparse(successful[0]).strip()
    try:
        compile(rendered, "<rendered-local-code-repair>", "exec")
    except (SyntaxError, ValueError, TypeError):
        return None
    if fence_language is None:
        return rendered
    return f"```{fence_language}\n{rendered}\n```"


__all__ = ["repair_inclusive_adjacent_interval_merge"]
