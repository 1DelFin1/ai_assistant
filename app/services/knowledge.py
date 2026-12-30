from sqlalchemy.orm import Session

from app.ai.embedding import EmbeddingTaskType, embed
from app.repositories.chunks import search_chunks


def search(db: Session, question: str, top_k: int = 3):
    vector = embed([question], task_type=EmbeddingTaskType.RETRIEVAL_QUERY)[0]
    return search_chunks(db, vector, top_k)


def get_context(db: Session, question: str):
    chunks = search(db, question)
    return [
        {"id": id, "content": content}
        for id, content, _ in chunks
    ]
