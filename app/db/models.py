from pgvector.sqlalchemy import Vector

from sqlalchemy import Text, Index
from sqlalchemy.orm import Mapped, mapped_column

from app.config import settings
from app.db.base import Base


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (
        Index(
            "idx_chunks_embedding",
            "embedding",
            postgresql_using="hnsw",
            posgresql_ops={"embedding": "vector_cosine_ops"}
        )
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    content: Mapped[str] = mapped_column(Text)
    embedding: Mapped[list[float]] = mapped_column(Vector(settings.embedding_dimensions))
