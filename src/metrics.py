import json
import re
from collections import Counter
from typing import Any, Tuple
from pydantic import ValidationError
from src.schemas import TroubleshootingReport


def extract_json_object(text: str) -> Tuple[dict[str, Any] | None, bool]:
    """Attempt to parse a JSON object from model output."""
    cleaned = text.strip()
    # Strip markdown fences if the model emitted them
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj, True
    except json.JSONDecodeError:
        pass
    # Fallback: extract first {...} block
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj, True
        except json.JSONDecodeError:
            pass
    return None, False


def token_f1(pred: str, ref: str) -> float:
    pred_tokens = re.findall(r"[a-z0-9_]+", pred.lower())
    ref_tokens = re.findall(r"[a-z0-9_]+", ref.lower())
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def score_prediction(raw_output: str, expected: dict[str, Any]) -> dict[str, Any]:
    parsed, is_valid_json = extract_json_object(raw_output)
    schema_valid = False
    category_match = 0.0
    severity_match = 0.0
    escalation_match = 0.0
    root_cause_f1 = 0.0

    if is_valid_json and parsed is not None:
        try:
            validated = TroubleshootingReport(**parsed)
            schema_valid = True
            category_match = float(validated.category == expected["category"])
            severity_match = float(validated.severity == expected["severity"])
            escalation_match = float(validated.requires_escalation == expected["requires_escalation"])
            root_cause_f1 = token_f1(validated.root_cause, expected["root_cause"])
        except ValidationError:
            # Partial field scoring even if schema validation fails
            category_match = float(parsed.get("category") == expected["category"])
            severity_match = float(parsed.get("severity") == expected["severity"])
            escalation_match = float(parsed.get("requires_escalation") == expected["requires_escalation"])
            if isinstance(parsed.get("root_cause"), str):
                root_cause_f1 = token_f1(parsed["root_cause"], expected["root_cause"])

    return {
        "valid_json": float(is_valid_json),
        "schema_valid": float(schema_valid),
        "category_accuracy": category_match,
        "severity_accuracy": severity_match,
        "escalation_accuracy": escalation_match,
        "root_cause_f1": root_cause_f1,
    }


def aggregate_scores(per_example: list[dict[str, Any]]) -> dict[str, float]:
    if not per_example:
        return {}
    keys = per_example[0].keys()
    return {k: round(sum(row[k] for row in per_example) / len(per_example), 4) for k in keys}
