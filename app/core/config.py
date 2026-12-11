import os
from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict

# Force load the .env file from the current directory
load_dotenv(dotenv_path=".env", override=True)


class Settings(BaseSettings):
    # Google Gemini Settings
    GEMINI_API_KEY: str

    # Neo4j Graph DB Settings
    NEO4J_URI: str
    NEO4J_USERNAME: str = "neo4j"
    NEO4J_PASSWORD: str

    # Pinecone Vector DB Settings
    PINECONE_API_KEY: str
    PINECONE_ENVIRONMENT: str = "us-east-1"
    PINECONE_INDEX_NAME: str = "enterprise-rag-index"

    # Application Settings
    APP_ENV: str = "development"
    LOG_LEVEL: str = "INFO"

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )


# Instantiate global settings object
settings = Settings()