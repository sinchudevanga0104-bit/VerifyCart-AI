"""Private Gemini AI routes for grounded explanations, complaint drafts, and Q&A."""

from fastapi import APIRouter, Depends
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
from sqlalchemy.orm.attributes import flag_modified

from backend.database import get_db
from backend.models import Report, User, VerificationResult
from backend.schemas.ai import (
    ChatRequest,
    ChatResponse,
    ComplaintRequest,
    ComplaintResponse,
    ExplainRequest,
    ExplainResponse,
)
from backend.services.auth_service import get_current_user
from backend.services.genai_service import (
    answer_verification_question,
    build_sanitized_verification_context,
    draft_complaint,
    explain_verification,
)
from backend.services.verification_service import get_owned_verification

router = APIRouter(prefix="/ai", tags=["Generative AI"])


def _load_owned_verification_and_context(
    db: Session,
    verification_id: int,
    user_id: int,
) -> tuple[VerificationResult, Report | None, dict]:
    verification = get_owned_verification(db, verification_id, user_id)
    report = verification.report
    context = build_sanitized_verification_context(verification, report)
    return verification, report, context


@router.post(
    "/explain",
    response_model=ExplainResponse,
    summary="Generate a grounded plain-language or multilingual verification explanation",
)
async def explain_verification_result(
    payload: ExplainRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ExplainResponse:
    """Summarize verified ML results in plain language without inventing defects."""
    verification, report, context = _load_owned_verification_and_context(
        db, payload.verification_id, current_user.id
    )
    source, explanation = await run_in_threadpool(
        explain_verification, context, language=payload.language
    )

    if payload.save_to_report:
        verification.explanation = explanation
        verification.pipeline_status = {
            **verification.pipeline_status,
            "explanation": source,
        }
        flag_modified(verification, "pipeline_status")
        if report is not None:
            report.summary_text = explanation
            report.report_payload = {
                **report.report_payload,
                "pipeline_status": verification.pipeline_status,
                "ai_explanation": {
                    "source": source,
                    "language": payload.language,
                    "text": explanation,
                },
            }
            flag_modified(report, "report_payload")
        db.commit()

    return ExplainResponse(
        verification_id=verification.id,
        language=payload.language,
        source=source,
        explanation=explanation,
    )


@router.post(
    "/complaint",
    response_model=ComplaintResponse,
    summary="Draft an evidence-grounded seller complaint from verification results",
)
async def create_complaint_draft(
    payload: ComplaintRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ComplaintResponse:
    """Draft a formal return/support complaint grounded in verified findings."""
    verification, report, context = _load_owned_verification_and_context(
        db, payload.verification_id, current_user.id
    )
    source, subject, body = await run_in_threadpool(
        draft_complaint, context, language=payload.language, tone=payload.tone
    )

    if payload.save_to_report and report is not None:
        report.report_payload = {
            **report.report_payload,
            "complaint_draft": {
                "source": source,
                "language": payload.language,
                "subject": subject,
                "body": body,
            },
        }
        flag_modified(report, "report_payload")
        db.commit()

    return ComplaintResponse(
        verification_id=verification.id,
        language=payload.language,
        source=source,
        subject=subject,
        body=body,
    )


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Answer customer questions grounded in their verification results",
)
async def verification_chatbot(
    payload: ChatRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Answer verification questions using only structured model results."""
    verification, _report, context = _load_owned_verification_and_context(
        db, payload.verification_id, current_user.id
    )
    history = [turn.model_dump() for turn in payload.history]
    source, answer = await run_in_threadpool(
        answer_verification_question,
        context,
        question=payload.question,
        language=payload.language,
        history=history,
    )
    return ChatResponse(
        verification_id=verification.id,
        language=payload.language,
        source=source,
        answer=answer,
    )
