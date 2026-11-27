from functools import lru_cache

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


# tous les réglages du projet, lus depuis le fichier .env
class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # connexion à la base postgres
    postgres_user: str = "research"
    postgres_password: SecretStr = SecretStr("research_dev_password")
    postgres_db: str = "research_agent"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    # choix du modèle llm et des clés api
    llm_provider: str = "deepseek"
    llm_model: str = ""
    llm_timeout_seconds: float = 60
    deepseek_api_key: SecretStr | None = None

    # moteur de recherche web
    search_provider: str = "tavily"
    tavily_api_key: SecretStr | None = None

    # limites pour qu'une mission ne coûte pas trop cher
    max_iterations: int = 40
    max_iterations_per_task: int = 8
    max_evaluations: int = 1
    max_searches: int = 25
    max_tokens_budget: int = 500_000
    max_cost_usd: float = 0.50
    mission_timeout_seconds: int = 900
    http_timeout_seconds: int = 15
    http_user_agent: str = ""

    # on construit l'adresse de connexion à la base
    @property
    def database_url(self) -> str:
        password = self.postgres_password.get_secret_value()
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


# on garde la config en cache pour ne la lire qu'une fois
@lru_cache
def lire_config() -> Settings:
    return Settings()
