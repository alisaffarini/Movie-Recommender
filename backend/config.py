from pydantic_settings import BaseSettings
from typing import Optional
import os
from pathlib import Path


class Settings(BaseSettings):
    # API Keys
    OPENAI_API_KEY: str
    
    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    MOVIES_METADATA_PATH: Path = BASE_DIR / "movies_metadata.csv"
    KEYWORDS_PATH: Path = BASE_DIR / "keywords.csv"
    CREDITS_PATH: Path = BASE_DIR / "credits.csv"
    RATINGS_PATH: Path = BASE_DIR / "ratings_small.csv"
    
    # LLM Settings
    LLM_MODEL: str = "gpt-4o-mini"
    EMBEDDING_MODEL: str = "text-embedding-3-small"
    
    # Recommendation Settings
    TOP_N_CANDIDATES: int = 50  # Number of movies to retrieve before final selection
    FINAL_RECOMMENDATIONS: int = 10  # Final number of recommendations
    
    # Cache settings
    USE_CACHE: bool = True
    
    class Config:
        # Look for .env file in parent directory (project root)
        env_file = str(Path(__file__).parent.parent / ".env")
        env_file_encoding = 'utf-8'
        case_sensitive = True


settings = Settings()

