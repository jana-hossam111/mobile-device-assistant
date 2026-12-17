"""Pydantic models: the Device contract + API request/response models."""
from typing import Dict, List, Literal

from pydantic import BaseModel, Field


class Device(BaseModel):
    brand: str = Field(..., examples=["Samsung"])
    model: str = Field(..., examples=["Galaxy S24 Ultra"])
    specs: Dict[str, str] = Field(..., examples=[{"display": "6.8 inch OLED"}])
    release_year: int = Field(..., examples=[2024])
    price_tier: Literal["budget", "mid-range", "flagship"]


class ExtractRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=500)


class ExtractResponse(Device):
    """brand, model, specs, release_year, price_tier (validated)."""


class SearchRequest(BaseModel):
    q: str = Field(..., min_length=1, max_length=500)


class SearchResult(BaseModel):
    document: str
    score: float


class SearchResponse(BaseModel):
    results: List[SearchResult]
