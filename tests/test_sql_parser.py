"""Unit tests for SQL capability parser and read-only SQLite executor."""

import sqlite3
import tempfile
import unittest
from pathlib import Path

from src.capability.sql_executor import evaluate_prediction, execute_sql_readonly
from src.capability.sql_parser import extract_sql_capabilities


class TestSQLParser(unittest.TestCase):
    def test_basic_filter_and_order(self):
        res = extract_sql_capabilities(
            "SELECT name FROM students WHERE age > 20 ORDER BY score DESC LIMIT 5"
        )
        self.assertFalse(res.used_fallback)
        self.assertIn("single_table_filter", res.nodes)
        self.assertIn("order_limit", res.nodes)
        self.assertNotIn("multi_table_join", res.nodes)

    def test_agg_group_having_join(self):
        sql = (
            "SELECT d.name, COUNT(DISTINCT e.id) FROM emp e "
            "JOIN dept d ON e.dept_id = d.id "
            "GROUP BY d.name HAVING COUNT(e.id) > 3"
        )
        res = extract_sql_capabilities(sql)
        self.assertFalse(res.used_fallback)
        for expected in ("aggregation", "group_by_having", "multi_table_join", "distinct"):
            self.assertIn(expected, res.nodes)

    def test_subquery_set_string_date_case_arith(self):
        sql = (
            "SELECT CASE WHEN score > 90 THEN 'A' ELSE 'B' END, "
            "ROUND(CAST(score AS REAL) / 100.0, 2) "
            "FROM exams WHERE STRFTIME('%Y', exam_date) = '2025' "
            "AND name LIKE 'A%' AND id IN (SELECT id FROM top_students) "
            "UNION SELECT 'C', 0.5 FROM fallback"
        )
        res = extract_sql_capabilities(sql)
        self.assertFalse(res.used_fallback)
        for expected in (
            "single_table_filter",
            "nested_subquery",
            "set_operations",
            "string_ops",
            "date_time_ops",
            "conditional_expr",
            "arithmetic_cast",
        ):
            self.assertIn(expected, res.nodes)


class TestSQLExecutor(unittest.TestCase):
    def test_readonly_execution_and_match(self):
        with tempfile.TemporaryDirectory() as td:
            db = Path(td) / "test.sqlite"
            conn = sqlite3.connect(db)
            conn.execute("CREATE TABLE t (id INT, val REAL)")
            conn.executemany("INSERT INTO t VALUES (?, ?)", [(1, 10.0), (2, 20.0)])
            conn.commit()
            conn.close()

            ok, cat, _ = evaluate_prediction(
                db,
                "SELECT id, val FROM t ORDER BY id DESC",
                "SELECT id, val FROM t ORDER BY id ASC",
            )
            self.assertTrue(ok)
            self.assertEqual(cat, "correct")

            out = execute_sql_readonly(db, "SELECT nonexistent FROM t")
            self.assertFalse(out.ok)
            self.assertEqual(out.error_type, "schema_error")


if __name__ == "__main__":
    unittest.main()
