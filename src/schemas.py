"""Module 4 schema (FR-4.1): exactly five fields, strictly typed, no extras."""
from typing import List

from pydantic import BaseModel, ConfigDict, Field, field_validator

from config import DISCLAIMER


class ClinicalSafetyReport(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    Eligible_For_Vaccine: bool = Field(
        ..., description="Whether the patient is eligible given risk and guidelines")
    Recommended_Dose_mg: float = Field(
        ..., ge=0, description="Recommended dose in mg (1 mg = 1000 mcg); must respect retrieved guideline bounds")
    Reasoning_Steps: List[str] = Field(
        ..., min_length=1, description="Ordered, human-readable reasoning steps behind the decision")
    FDA_Safety_Warnings_Cited: List[str] = Field(
        ..., description="Exact guideline snippets the recommendation relies on")
    Disclaimer: str = Field(
        default=DISCLAIMER, description="Must always be present in the final report")

    @field_validator("Disclaimer")
    @classmethod
    def disclaimer_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Disclaimer must be non-empty")
        return v
