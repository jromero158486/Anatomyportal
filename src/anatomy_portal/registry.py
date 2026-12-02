"""Dataset registry and label maps (YAML, validated with pydantic)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = REPO_ROOT / "configs"


def default_data_dir() -> Path:
    return Path(os.environ.get("ANATOMY_PORTAL_DATA", Path.home() / "data" / "anatomy-portal"))


class Dataset(BaseModel):
    id: str
    title: str
    version: str
    modality: str
    licence: str
    licence_url: str
    source_url: str
    download_url: str
    archive_bytes: int
    archive_md5: str | None = None
    archive_sha256: str | None = None
    layout: str
    citation: str
    attribution_required: bool = True
    # Required attribution, e.g. the NLM credit line.
    credit: str = ""
    # Allow processed derivatives in static exports.
    redistributable: bool = False
    approved: bool = False
    # Label provenance: manual, model-generated or analytic.
    reference: Literal["manual", "model", "analytic"] = "model"
    default_cases: list[str] = Field(default_factory=list)
    # Single-labelmap archives: label value -> label-map name (unlisted values are dropped).
    label_names: dict[int, str] = Field(default_factory=dict)
    notes: str = ""


class Registry(BaseModel):
    datasets: list[Dataset]

    def get(self, dataset_id: str) -> Dataset:
        for d in self.datasets:
            if d.id == dataset_id:
                return d
        raise KeyError(f"unknown dataset {dataset_id!r}; known: {[d.id for d in self.datasets]}")


class Label(BaseModel):
    id: int = Field(ge=1, le=255)
    name: str
    color: str = Field(pattern=r"^#[0-9a-fA-F]{6}$")


class LabelMap(BaseModel):
    name: str
    labels: list[Label]

    @field_validator("labels")
    @classmethod
    def _unique(cls, labels: list[Label]) -> list[Label]:
        ids = [lbl.id for lbl in labels]
        names = [lbl.name for lbl in labels]
        if len(set(ids)) != len(ids) or len(set(names)) != len(names):
            raise ValueError("label ids and names must be unique")
        return labels

    def names(self) -> list[str]:
        return [lbl.name for lbl in self.labels]


def load_registry(path: Path | None = None) -> Registry:
    path = path or CONFIG_DIR / "datasets.yaml"
    return Registry.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def load_labelmap(path_or_name: str | Path = "abdomen") -> LabelMap:
    path = Path(path_or_name)
    if not path.suffix:
        path = CONFIG_DIR / "labelmaps" / f"{path_or_name}.yaml"
    return LabelMap.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def reference_kind(case_dir: Path) -> str:
    """'manual'/'analytic'/'model' from the registry entry of the case's source dataset."""
    rec_path = case_dir / "run_record.json"
    source = json.loads(rec_path.read_text()).get("source") if rec_path.exists() else None
    if not source:
        return "unverified"
    try:
        return load_registry().get(str(source["dataset"])).reference
    except KeyError:
        return "unverified"
