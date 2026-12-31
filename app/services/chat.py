from sqlalchemy.orm import Session

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.language_models import BaseLanguageModel


from app.ai.prompts import SYSTEM_PROMPT
from app.services.knowledge import get_context


def answer(db: Session, question: str, llm: BaseLanguageModel):
    context = get_context(db, question)

    if not context:
        return "В базе знаний нет информации для ответа"

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", f"Контекст: {context}, запрос: {question}"),
    ])

    chain = prompt | llm
    return chain.invoke({"context": context, "question": question}).text()


