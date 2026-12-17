"""Pydantic schemas for Module 12 Gemini explanations, complaints, and chatbot."""

from typing import Literal
from pydantic import BaseModel, Field


class ExplainRequest(BaseModel):
    """Request to generate a plain-language or translated verification explanation."""

    verification_id: int
    language: str = Field(default="English", min_length=2, max_length=40)
    save_to_report: bool = True


class ExplainResponse(BaseModel):
    """Grounded explanation response."""

    verification_id: int
    language: str
    source: Literal["gemini", "deterministic_fallback"]
    explanation: str


class ComplaintRequest(BaseModel):
    """Request to draft a seller/platform complaint from verified discrepancies."""

    verification_id: int
    language: str = Field(default="English", min_length=2, max_length=40)
    tone: Literal["formal", "concise"] = "formal"
    save_to_report: bool = True


class ComplaintResponse(BaseModel):
    """Structured return/replacement complaint draft."""

    verification_id: int
    language: str
    source: Literal["gemini", "deterministic_fallback"]
    subject: str
    body: str


class ChatTurn(BaseModel):
    """One prior turn in the verification assistant conversation."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    """Verification-scoped Q&A chatbot request."""

    verification_id: int
    question: str = Field(min_length=1, max_length=1000)
    language: str = Field(default="English", min_length=2, max_length=40)
    history: list[ChatTurn] = Field(default_factory=list, max_length=10)


class ChatResponse(BaseModel):
    """Grounded assistant reply."""

    verification_id: int
    language: str
    source: Literal["gemini", "deterministic_fallback"]
    answer: str
