"""Read-only, timeout-protected SQLite SQL execution evaluator for Spider and BIRD.

Compares predicted SQL execution results against gold SQL results and classifies
execution outcomes into structured error types for T1 auditing, T2 mastery, and T3 error profiling.
"""

from __future__ import annotations

import math
import multiprocessing as mp
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple


@dataclass
class ExecOutcome:
    ok: bool
    rows: Optional[List[Tuple[Any, ...]]] = None
    error_type: Optional[str] = None
    error_msg: Optional[str] = None


def _normalize_cell(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        # Normalize integer-valued floats (e.g. 5.0 == 5) and round to 6 decimals
        if abs(val - round(val)) < 1e-6:
            return int(round(val))
        return round(val, 6)
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace").strip()
    if isinstance(val, str):
        return val.strip()
    return str(val)


def _normalize_rows(rows: List[Tuple[Any, ...]], max_rows: int = 10000) -> List[Tuple[Any, ...]]:
    return [tuple(_normalize_cell(c) for c in r) for r in rows[:max_rows]]


def _classify_sqlite_error(msg: str) -> str:
    low = msg.lower()
    if "syntax error" in low or "unrecognized token" in low or "incomplete input" in low:
        return "syntax_error"
    if "no such table" in low or "no such column" in low or "ambiguous column" in low:
        return "schema_error"
    if "no such function" in low or "wrong number of arguments" in low:
        return "function_error"
    return "runtime_error"


def _worker_exec(db_path: str, sql: str, q: mp.Queue) -> None:
    try:
        uri = f"file:{Path(db_path).resolve()}?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchmany(10001)
        conn.close()
        q.put(("ok", rows))
    except sqlite3.Error as exc:
        q.put(("err", _classify_sqlite_error(str(exc)), str(exc)[:300]))
    except Exception as exc:
        q.put(("err", "runtime_error", str(exc)[:300]))


def execute_sql_readonly(db_path: str | Path, sql: str, timeout_sec: float = 10.0) -> ExecOutcome:
    """Execute a SQLite query in read-only mode inside a subprocess with hard timeout."""
    if not sql or not sql.strip():
        return ExecOutcome(ok=False, error_type="empty_sql", error_msg="empty sql")
    if not Path(db_path).exists():
        return ExecOutcome(ok=False, error_type="missing_db", error_msg=f"db not found: {db_path}")

    # Fast path using sqlite3 interrupt handler in-process? Subprocess guarantees true kill on runaway joins.
    ctx = mp.get_context("fork")
    q: mp.Queue = ctx.Queue(maxsize=1)
    p = ctx.Process(target=_worker_exec, args=(str(db_path), sql, q))
    p.start()
    p.join(timeout=timeout_sec)
    if p.is_alive():
        p.terminate()
        p.join(timeout=2.0)
        if p.is_alive():
            p.kill()
            p.join(timeout=1.0)
        return ExecOutcome(ok=False, error_type="timeout", error_msg=f"timeout > {timeout_sec}s")

    if q.empty():
        return ExecOutcome(ok=False, error_type="crash", error_msg="worker exited without result")

    res = q.get()
    if res[0] == "ok":
        return ExecOutcome(ok=True, rows=_normalize_rows(res[1]))
    return ExecOutcome(ok=False, error_type=res[1], error_msg=res[2])


def results_match(
    pred_rows: List[Tuple[Any, ...]],
    gold_rows: List[Tuple[Any, ...]],
    order_sensitive: bool = False,
) -> bool:
    """Compare normalized query result sets following standard Text-to-SQL EX semantics."""
    if len(pred_rows) != len(gold_rows):
        return False
    if order_sensitive:
        return pred_rows == gold_rows
    # Multiset equality (sort by deterministic string-safe key)
    def _sort_key(row: Tuple[Any, ...]):
        return tuple((type(x).__name__, "" if x is None else str(x)) for x in row)

    return sorted(pred_rows, key=_sort_key) == sorted(gold_rows, key=_sort_key)


def evaluate_prediction(
    db_path: str | Path,
    pred_sql: str,
    gold_sql: str,
    timeout_sec: float = 10.0,
    gold_rows_cache: Optional[List[Tuple[Any, ...]]] = None,
) -> Tuple[bool, str, Optional[str]]:
    """Return (is_correct, category, detail_msg)."""
    if gold_rows_cache is not None:
        gold_rows = gold_rows_cache
    else:
        gold_out = execute_sql_readonly(db_path, gold_sql, timeout_sec=timeout_sec)
        if not gold_out.ok or gold_out.rows is None:
            return False, "gold_exec_failed", gold_out.error_msg
        gold_rows = gold_out.rows

    pred_out = execute_sql_readonly(db_path, pred_sql, timeout_sec=timeout_sec)
    if not pred_out.ok or pred_out.rows is None:
        return False, pred_out.error_type or "runtime_error", pred_out.error_msg

    # Order-sensitive only if gold SQL explicitly has ORDER BY without ties? Standard BIRD/Spider uses set/multiset match.
    if results_match(pred_out.rows, gold_rows, order_sensitive=False):
        return True, "correct", None

    if len(pred_out.rows) == 0 and len(gold_rows) > 0:
        return False, "empty_result", "predicted query returned 0 rows"
    return False, "wrong_result", f"pred_len={len(pred_out.rows)} gold_len={len(gold_rows)}"
