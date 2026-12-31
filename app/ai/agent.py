from langchain.tools import tool
from langchain_core.language_models import BaseChatModel
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from app.ai.prompts import SYSTEM_PROMPT
from app.db.session import SessionLocal
from app.services.knowledge import get_context


memory_saver = InMemorySaver()


@tool
def search_base(question: str):
    """Ищет документы векторным поиском по запросу пользователя"""
    with SessionLocal as db:
        return get_context(db, question)

def build_agent(llm: BaseChatModel):
    return create_agent(
        model=llm,
        checkpointer=memory_saver,
        tools=[search_base],
        system_prompt=SYSTEM_PROMPT,
    )
