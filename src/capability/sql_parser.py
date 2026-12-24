"""Deterministic SQL AST capability node parser and structural capability graph.

Implements 13 SQL syntactic capability nodes (within the taskbook's 10-15 target range)
using sqlglot (SQLite dialect) with explicit parse-failure tracking.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Set, Tuple

import sqlglot
from sqlglot import exp


SQL_CAPABILITY_NODES: List[Dict[str, str]] = [
    {
        "id": "single_table_filter",
        "name": "单表过滤 (WHERE)",
        "description": "WHERE filtering predicates on base tables (comparisons, IN, BETWEEN, IS NULL, boolean logic).",
    },
    {
        "id": "aggregation",
        "name": "聚合函数 (AGG)",
        "description": "Aggregate functions: COUNT, SUM, AVG, MIN, MAX.",
    },
    {
        "id": "group_by_having",
        "name": "分组与分组后筛选 (GROUP BY / HAVING)",
        "description": "GROUP BY and/or HAVING clauses.",
    },
    {
        "id": "order_limit",
        "name": "排序与取前几条 (ORDER/LIMIT)",
        "description": "ORDER BY and/or LIMIT clauses.",
    },
    {
        "id": "multi_table_join",
        "name": "多表连接 (JOIN)",
        "description": "Explicit JOIN or multi-table FROM comma-join.",
    },
    {
        "id": "nested_subquery",
        "name": "嵌套子查询/CTE (SUBQUERY)",
        "description": "Subqueries in WHERE/FROM/SELECT/HAVING or WITH CTEs.",
    },
    {
        "id": "set_operations",
        "name": "集合运算 (SET OPS)",
        "description": "UNION, UNION ALL, INTERSECT, EXCEPT.",
    },
    {
        "id": "string_ops",
        "name": "字符串与模式匹配 (STRING)",
        "description": "LIKE, GLOB, SUBSTR, INSTR, LOWER, UPPER, LENGTH, TRIM, REPLACE, CONCAT, ||.",
    },
    {
        "id": "date_time_ops",
        "name": "日期与时间函数 (DATETIME)",
        "description": "STRFTIME, DATE, TIME, DATETIME, JULIANDAY, YEAR, MONTH, DAY.",
    },
    {
        "id": "conditional_expr",
        "name": "条件表达式 (CASE/IIF)",
        "description": "CASE WHEN, IIF, COALESCE, IFNULL, NULLIF.",
    },
    {
        "id": "arithmetic_cast",
        "name": "算术与类型转换 (ARITH/CAST)",
        "description": "Arithmetic operators (+, -, *, /, %), CAST, ROUND, ABS.",
    },
    {
        "id": "distinct",
        "name": "去重 (DISTINCT)",
        "description": "SELECT DISTINCT or COUNT(DISTINCT ...).",
    },
]

NODE_IDS: List[str] = [n["id"] for n in SQL_CAPABILITY_NODES]

# Version 1 capability graph: Structural given graph (syntactic containment / prerequisite edges)
STRUCTURAL_SQL_EDGES: List[Tuple[str, str, str]] = [
    ("single_table_filter", "multi_table_join", "prerequisite"),
    ("single_table_filter", "string_ops", "co_occurrence_filter"),
    ("single_table_filter", "date_time_ops", "co_occurrence_filter"),
    ("single_table_filter", "conditional_expr", "predicate_extension"),
    ("single_table_filter", "arithmetic_cast", "expression_extension"),
    ("single_table_filter", "nested_subquery", "prerequisite"),
    ("aggregation", "group_by_having", "containment"),
    ("aggregation", "order_limit", "co_occurrence_topk"),
    ("aggregation", "distinct", "containment"),
    ("aggregation", "arithmetic_cast", "ratio_computation"),
    ("conditional_expr", "aggregation", "conditional_agg"),
    ("multi_table_join", "nested_subquery", "multi_table_composition"),
    ("nested_subquery", "set_operations", "multi_query_composition"),
    ("arithmetic_cast", "order_limit", "computed_sort"),
    ("date_time_ops", "group_by_having", "temporal_grouping"),
    ("date_time_ops", "order_limit", "temporal_ordering"),
]

STRING_FUNC_NAMES = {
    "SUBSTR",
    "SUBSTRING",
    "INSTR",
    "LOWER",
    "UPPER",
    "LENGTH",
    "TRIM",
    "LTRIM",
    "RTRIM",
    "REPLACE",
    "CONCAT",
    "PRINTF",
    "CHAR",
    "UNICODE",
}

DATETIME_FUNC_NAMES = {
    "STRFTIME",
    "DATE",
    "TIME",
    "DATETIME",
    "JULIANDAY",
    "UNIXEPOCH",
    "TIMEDIFF",
    "YEAR",
    "MONTH",
    "DAY",
    "CURRENT_DATE",
    "CURRENT_TIME",
    "CURRENT_TIMESTAMP",
}

CONDITIONAL_FUNC_NAMES = {
    "IIF",
    "IF",
    "COALESCE",
    "IFNULL",
    "NULLIF",
}

ARITH_FUNC_NAMES = {
    "ROUND",
    "ABS",
    "FLOOR",
    "CEIL",
    "CEILING",
    "MOD",
    "POWER",
    "SQRT",
}


@dataclass
class ParseResult:
    nodes: List[str]
    used_fallback: bool
    parse_error: str | None = None


def _func_name(node: exp.Expression) -> str:
    if isinstance(node, exp.Anonymous):
        return (node.name or "").upper()
    return (node.sql_name() or "").upper()


def _regex_fallback(sql: str) -> List[str]:
    upper = sql.upper()
    found: Set[str] = set()
    if re.search(r"\bWHERE\b", upper):
        found.add("single_table_filter")
    if re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", upper):
        found.add("aggregation")
    if re.search(r"\b(GROUP\s+BY|HAVING)\b", upper):
        found.add("group_by_having")
    if re.search(r"\b(ORDER\s+BY|LIMIT)\b", upper):
        found.add("order_limit")
    if re.search(r"\bJOIN\b", upper):
        found.add("multi_table_join")
    if len(re.findall(r"\bSELECT\b", upper)) > 1 or re.search(r"\bWITH\b", upper):
        found.add("nested_subquery")
    if re.search(r"\b(UNION|INTERSECT|EXCEPT)\b", upper):
        found.add("set_operations")
    if re.search(r"\b(LIKE|GLOB|SUBSTR|INSTR|LOWER|UPPER|LENGTH|TRIM|REPLACE)\b|\|\|", upper):
        found.add("string_ops")
    if re.search(r"\b(STRFTIME|JULIANDAY|DATETIME|DATE\s*\(|TIME\s*\()", upper):
        found.add("date_time_ops")
    if re.search(r"\b(CASE\s+WHEN|IIF\s*\(|COALESCE\s*\(|IFNULL\s*\(|NULLIF\s*\()", upper):
        found.add("conditional_expr")
    if re.search(r"\b(CAST\s*\(|ROUND\s*\(|ABS\s*\()|[\+\-\*\/\%]", upper):
        found.add("arithmetic_cast")
    if re.search(r"\bDISTINCT\b", upper):
        found.add("distinct")
    return [n for n in NODE_IDS if n in found]


def extract_sql_capabilities(sql: str) -> ParseResult:
    """Extract capability node IDs from a SQLite SQL query using sqlglot AST."""
    if not sql or not sql.strip():
        return ParseResult(nodes=[], used_fallback=True, parse_error="empty_sql")

    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
    except Exception as exc:
        return ParseResult(
            nodes=_regex_fallback(sql),
            used_fallback=True,
            parse_error=str(exc)[:200],
        )

    found: Set[str] = set()

    # 1. WHERE filter
    if tree.find(exp.Where) is not None:
        found.add("single_table_filter")

    # 2. Aggregation
    if tree.find(exp.AggFunc) is not None:
        found.add("aggregation")

    # 3. GROUP BY / HAVING
    if tree.find(exp.Group) is not None or tree.find(exp.Having) is not None:
        found.add("group_by_having")

    # 5. ORDER BY / LIMIT
    if tree.find(exp.Order) is not None or tree.find(exp.Limit) is not None:
        found.add("order_limit")

    # 6. Multi-table JOIN (explicit JOIN or >1 tables in any single SELECT's FROM/JOIN)
    if tree.find(exp.Join) is not None:
        found.add("multi_table_join")
    else:
        for sel in tree.find_all(exp.Select):
            from_clause = sel.args.get("from")
            if from_clause is not None:
                tables_in_from = list(from_clause.find_all(exp.Table))
                if len(tables_in_from) >= 2:
                    found.add("multi_table_join")
                    break

    # 7. Nested subquery or CTE
    selects = list(tree.find_all(exp.Select))
    if (
        tree.find(exp.Subquery) is not None
        or tree.find(exp.CTE) is not None
        or tree.find(exp.Exists) is not None
        or (len(selects) > 1 and tree.find(exp.Union) is None)
    ):
        # Note: a pure UNION of 2 flat SELECTs is set_operations, not nested_subquery
        has_real_nesting = (
            tree.find(exp.Subquery) is not None
            or tree.find(exp.CTE) is not None
            or tree.find(exp.Exists) is not None
        )
        if not has_real_nesting:
            # Check if any Select has an ancestor Select (not just sibling under Union/Intersect/Except)
            for s in selects:
                p = s.parent
                while p is not None:
                    if isinstance(p, exp.Select):
                        has_real_nesting = True
                        break
                    p = p.parent
                if has_real_nesting:
                    break
        if has_real_nesting:
            found.add("nested_subquery")

    # 8. Set operations (UNION, INTERSECT, EXCEPT)
    if (
        tree.find(exp.Union) is not None
        or tree.find(exp.Intersect) is not None
        or tree.find(exp.Except) is not None
    ):
        found.add("set_operations")

    # 9. String ops
    if (
        tree.find(exp.Like) is not None
        or tree.find(exp.ILike) is not None
        or tree.find(exp.Glob) is not None
        or tree.find(exp.DPipe) is not None
        or tree.find(exp.Substring) is not None
        or tree.find(exp.Lower) is not None
        or tree.find(exp.Upper) is not None
        or tree.find(exp.Length) is not None
        or tree.find(exp.Trim) is not None
        or tree.find(exp.Concat) is not None
    ):
        found.add("string_ops")

    # 10. Date/time ops & 11. Conditional & 12. Arithmetic/Cast via AST + Func scan
    if tree.find(exp.Case) is not None or tree.find(exp.If) is not None or tree.find(exp.Coalesce) is not None or tree.find(exp.Nullif) is not None:
        found.add("conditional_expr")

    if (
        tree.find(exp.Cast) is not None
        or tree.find(exp.TryCast) is not None
        or tree.find(exp.Add) is not None
        or tree.find(exp.Sub) is not None
        or tree.find(exp.Mul) is not None
        or tree.find(exp.Div) is not None
        or tree.find(exp.Mod) is not None
        or tree.find(exp.Round) is not None
        or tree.find(exp.Abs) is not None
    ):
        found.add("arithmetic_cast")

    if tree.find(exp.Distinct) is not None:
        found.add("distinct")
    else:
        for sel in selects:
            if sel.args.get("distinct") is not None:
                found.add("distinct")
                break

    for fn in tree.find_all(exp.Func):
        fname = _func_name(fn)
        if fname in STRING_FUNC_NAMES:
            found.add("string_ops")
        if fname in DATETIME_FUNC_NAMES:
            found.add("date_time_ops")
        if fname in CONDITIONAL_FUNC_NAMES:
            found.add("conditional_expr")
        if fname in ARITH_FUNC_NAMES:
            found.add("arithmetic_cast")

    # Also check TimeToStr / StrToTime / Date / StrToDate nodes in sqlglot
    for dt_cls in (exp.TimeToStr, exp.StrToTime, exp.Date, exp.StrToDate, exp.DateDiff, exp.CurrentDate, exp.CurrentTimestamp):
        if tree.find(dt_cls) is not None:
            found.add("date_time_ops")
            break

    ordered = [n for n in NODE_IDS if n in found]
    return ParseResult(nodes=ordered, used_fallback=False, parse_error=None)


def normalize_sql(sql: str) -> str:
    """Canonicalize SQLite SQL formatting via sqlglot to remove style confounds between Gold and Teacher."""
    if not sql or not sql.strip():
        return ""
    try:
        out = sqlglot.transpile(sql, read="sqlite", write="sqlite", pretty=False)
        if out and out[0].strip():
            return out[0].strip()
    except Exception:
        pass
    return " ".join(sql.strip().split())


def build_structural_graph_dict() -> Dict:
    """Return a serializable representation of Version 1 (structural given) SQL capability graph."""
    return {
        "graph_type": "structural_given_graph",
        "domain": "text_to_sql",
        "nodes": SQL_CAPABILITY_NODES,
        "edges": [
            {"source": u, "target": v, "relation": rel, "weight": 1.0}
            for u, v, rel in STRUCTURAL_SQL_EDGES
        ],
    }
