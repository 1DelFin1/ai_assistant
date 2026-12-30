from fastapi import APIRouter

from app.ai.llm import LLMDep
from app.db.session import SessionDep
from app.schemas import ChatRequest, ChatResponse
from app.services.chat import answer

router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: LLMDep,
    db: SessionDep,
):
    return ChatResponse(answer=answer(db, payload.question, llm))
