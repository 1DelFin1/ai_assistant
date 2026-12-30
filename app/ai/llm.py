from typing import Annotated

from functools import cache

from fastapi import Depends

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseLanguageModel

from app.config import settings


@cache
def get_llm() -> BaseLanguageModel:
    return init_chat_model(
        model=settings.chat_model,
        model_provider=settings.chat_model_provider,
        api_key=settings.chat_model_api_key,
        timeout=20,
        max_retries=0,
    )

LLMDep = Annotated[BaseLanguageModel, Depends(get_llm)]