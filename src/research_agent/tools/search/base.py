from abc import ABC, abstractmethod

from pydantic import BaseModel

from research_agent.core.exceptions import ToolExecutionError


# un résultat de recherche web
class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str = ""
    score: float | None = None
    published_date: str | None = None


# erreur pendant une recherche
class SearchError(ToolExecutionError):
    pass


# classe de base pour les moteurs de recherche
class SearchProvider(ABC):
    name: str

    @abstractmethod
    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        pass
