import json

SYSTEM_PROMPT = (
    "You are an expert Site Reliability Engineer. "
    "Analyze the provided technical incident report and respond ONLY with a valid JSON object "
    "matching this schema: "
    '{"category": "network|database|kubernetes|auth|storage|performance", '
    '"severity": "low|medium|high|critical", '
    '"root_cause": "string", '
    '"recommended_actions": ["step 1", "step 2"], '
    '"requires_escalation": true|false}. '
    "Do not include markdown code fences or extra commentary."
)


def format_user_prompt(incident_text: str) -> str:
    return f"Incident Report:\n{incident_text.strip()}\n\nReturn the structured JSON diagnosis."


def format_chat_messages(incident_text: str, target_json: dict | None = None) -> list[dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": format_user_prompt(incident_text)},
    ]
    if target_json is not None:
        messages.append({"role": "assistant", "content": json.dumps(target_json, ensure_ascii=False)})
    return messages
