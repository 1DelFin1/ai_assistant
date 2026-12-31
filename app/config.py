from dotenv import load_dotenv

from pydantic_settings import BaseSettings, SettingsConfigDict

load_dotenv()


class Settings(BaseSettings):
    chat_model_api_key: str = ""
    chat_model: str = "gemini-3.6-flash"
    chat_model_provider: str = "google_genai"
    embedding_model: str = "gemini-embedding-001"
    embedding_dimensions: int = 768
    max_distance: float = 0.3
    database_url: str = ""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )


settings = Settings()