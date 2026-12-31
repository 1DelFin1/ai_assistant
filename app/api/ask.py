from fastapi import APIRouter

from app.ai.agent import build_agent
from app.ai.llm import LLMDep
from app.db.session import SessionDep
from app.schemas import AgentRequest, ChatRequest, ChatResponse
from app.services.chat import answer

router = APIRouter()


@router.post("/ask")
def ask(
    payload: ChatRequest,
    llm: LLMDep,
    db: SessionDep,
):
    return ChatResponse(answer=answer(db, payload.question, llm))


@router.post("/agent")
def ask(
    payload: AgentRequest,
    llm: LLMDep,
):
    agent = build_agent(llm)

    results = agent.invoke(
        {"messages": [("human", payload.question)]},
        config={
            "configurable": {
                "thread_id": payload.thread_id
            }
        }
    )

    return ChatResponse(answer=results["messages"][-1].text)