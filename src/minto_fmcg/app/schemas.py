from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DailyRunRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    as_of: date
    retry_failed: bool = False


class ReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_key: str = Field(pattern=r"^[a-f0-9]{20}$")
    review_id: str = Field(pattern=r"^[a-f0-9]{16}$")
    action: Literal["acknowledged", "rejected", "needs_information", "approved_for_external_review"]
    reviewer: str = Field(min_length=1, max_length=100)
    reason: str = Field(min_length=3, max_length=1000)


class WorkspaceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,49}$")
    name: str = Field(min_length=1, max_length=100)
    kind: Literal["daily_sales", "sales_transactions", "inventory_snapshots", "general_table"]
    currency: str = Field(pattern=r"^(?:[A-Z]{3}|MULTI)$")
    unit: str = Field(min_length=1, max_length=50)
    provenance_mode: Literal["company", "synthetic", "public_benchmark"] = "company"
    keys: list[str] = Field(default_factory=list, max_length=8)
    source_system: str = Field(min_length=1, max_length=100)
    timezone: str = "Africa/Nairobi"

    @model_validator(mode="after")
    def validate_contract(self):
        from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

        try:
            ZoneInfo(self.timezone)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError("Unknown business timezone") from exc
        if self.kind == "general_table" and (
            not self.keys
            or any(not key.strip() for key in self.keys)
            or len(set(self.keys)) != len(self.keys)
        ):
            raise ValueError("General tables need explicit, unique business-key columns")
        if self.currency == "MULTI" and self.kind != "general_table":
            raise ValueError("Sales and inventory workspaces require one declared currency")
        return self


class ImportRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    workspace: str = Field(pattern=r"^[a-z][a-z0-9_-]{0,49}$")
    upload_id: str = Field(pattern=r"^[a-f0-9]{64}\.(csv|xlsx|parquet)$")
    mapping: dict[str, str] = Field(default_factory=dict, max_length=150)
    date_format: Literal["%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"] = "%Y-%m-%d"
    sheet: str | int = 0
    mode: Literal["append", "correct"] = "append"
    reason: str = Field(default="", max_length=1000)
    expected_version: str | None = None
    retry_failed: bool = False

    @model_validator(mode="after")
    def reasoned_correction(self):
        if self.mode == "correct" and (len(self.reason.strip()) < 3 or not self.expected_version):
            raise ValueError("Corrections require a reason and the version being corrected")
        return self
