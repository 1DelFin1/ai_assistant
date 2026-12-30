from pathlib import Path

from app.ai.embedding import EmbeddingTaskType, embed
from app.db.session import SessionLocal
from app.repositories.chunks import add_chunks

BASE_DIR = Path(__file__).resolve().parent

def main() -> None:
    paths = sorted((BASE_DIR / "data" / "docs").glob("*.md"))
    texts = [path.read_text(encoding="utf-8") for path in paths]
    vectors = embed(texts, EmbeddingTaskType.RETRIEVAL_DOCUMENT)

    with SessionLocal.begin() as db:
        add_chunks(db, texts, vectors)

    print(f"Проиндексировано документов: {len(texts)}")


if __name__ == "__main__":
    main()
