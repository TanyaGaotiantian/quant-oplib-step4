"""Workbook CLI transport for the production evaluator."""
import json
import sys

from . import OplibError
from .excel import evaluate_excel


def main():
    try:
        request = json.load(sys.stdin)
        result = evaluate_excel(**request)
    except (OplibError, TypeError, ValueError, OSError) as exc:
        print(json.dumps({"ok": False, "error": {"code": getattr(exc, "code", "E_EXCEL"), "message": str(exc)}}, ensure_ascii=False))
        return 1
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
