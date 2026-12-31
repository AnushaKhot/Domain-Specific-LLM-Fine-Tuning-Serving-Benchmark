from typing import List, Literal
from pydantic import BaseModel, Field


Severity = Literal["low", "medium", "high", "critical"]
Category = Literal["network", "database", "kubernetes", "auth", "storage", "performance"]


class TroubleshootingReport(BaseModel):
    category: Category = Field(..., description="Primary technical domain of the incident.")
    severity: Severity = Field(..., description="Operational severity level.")
    root_cause: str = Field(..., min_length=5, description="Concise technical root cause.")
    recommended_actions: List[str] = Field(..., min_items=1, max_items=5, description="Ordered remediation steps.")
    requires_escalation: bool = Field(..., description="True if on-call SRE/tier-3 escalation is needed.")
