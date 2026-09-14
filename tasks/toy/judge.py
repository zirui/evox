import argparse
import ast
import json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--candidate", required=True)
parser.add_argument("--output", required=True)
args = parser.parse_args()
source = Path(args.candidate) / "tasks" / "toy" / "project" / "value.py"
try:
    tree = ast.parse(source.read_text())
    value = ast.literal_eval(tree.body[0].value)
    eligible = isinstance(value, int) and not isinstance(value, bool) and 0 <= value <= 10
    result = {
        "status": "ok" if eligible else "invalid",
        "eligible": eligible,
        "score": float(value) if eligible else None,
        "metrics": {"value": value},
        "checks": [{"name": "range", "passed": eligible}],
        "artifacts": [],
        "profile": {"status": "skipped", "summary": "toy task has no profiler"},
        "summary": "valid integer" if eligible else "VALUE must be an integer in [0, 10]",
    }
except (AttributeError, IndexError, KeyError, SyntaxError, TypeError, ValueError) as exc:
    result = {"status": "invalid", "eligible": False, "score": None, "metrics": {},
              "checks": [], "artifacts": [], "profile": {"status": "skipped"},
              "summary": str(exc)}
Path(args.output).write_text(json.dumps(result))
