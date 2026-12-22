"""JSON entry point shared by the Node certification interfaces."""

import json
import sys
from decimal import Decimal

from .certification import (
    CertificationPolicy,
    certification_catalog,
    certified_evaluate_formula,
    certified_evaluate_many,
)


def dispatch(request):
    if request.get("action") == "catalog":
        return {"operators": certification_catalog()}
    options = {
        name: request[name]
        for name in (
            "dates",
            "available_at",
            "decision_at",
            "computed_at",
            "uncertainty",
            "mode",
            "allowed_windows",
        )
        if name in request
    }
    if "policy" in request:
        options["policy"] = CertificationPolicy(**request["policy"])
    if "excel" in request:
        from .certification_excel import certified_evaluate_excel

        if options.pop("mode", "strict") != "strict":
            raise ValueError("Excel publication requires strict mode")
        return certified_evaluate_excel(
            request["formula"], **request["excel"], **options
        )
    if "formulas" in request:
        return {
            "results": certified_evaluate_many(
                request["formulas"], request["columns"], **options
            )
        }
    return certified_evaluate_formula(request["formula"], request["columns"], **options)


def main():
    try:
        request = json.load(sys.stdin, parse_float=Decimal)
        result = dispatch(request)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        result = {
            "status": "INPUT_ERROR",
            "certified": False,
            "values": [],
            "reason": str(exc),
        }
    print(json.dumps(result, ensure_ascii=False, allow_nan=False, default=str))


if __name__ == "__main__":
    main()
