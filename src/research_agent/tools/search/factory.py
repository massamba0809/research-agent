import httpx

from research_agent.config import Settings
from research_agent.core.exceptions import ResearchAgentError
from research_agent.tools.search.base import SearchProvider
from research_agent.tools.search.tavily import TavilySearchProvider


# erreur de configuration du moteur de recherche
class SearchConfigurationError(ResearchAgentError):
    pass


# on crée le moteur de recherche choisi dans la config
def creer_fournisseur_recherche(settings: Settings, http_client: httpx.AsyncClient) -> SearchProvider:
    provider = settings.search_provider.lower().strip()
    if provider == "tavily":
        key = settings.tavily_api_key
        if key is None or not key.get_secret_value().strip():
            raise SearchConfigurationError("Clé manquante : définissez TAVILY_API_KEY dans .env.")
        return TavilySearchProvider(key.get_secret_value().strip(), http_client)
    raise SearchConfigurationError(f"Fournisseur de recherche inconnu : '{provider}'.")
