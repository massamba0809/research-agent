import httpx

from research_agent.config import Settings
from research_agent.llm.base import LLMClient
from research_agent.llm.factory import creer_client_llm
from research_agent.research.engine import ResearchSession
from research_agent.tools.search.factory import creer_fournisseur_recherche


# crée le client llm, le client http et la session de recherche
def creer_dependances(settings: Settings) -> tuple[LLMClient, httpx.AsyncClient, ResearchSession]:
    llm = creer_client_llm(settings)
    http_client = httpx.AsyncClient(timeout=settings.http_timeout_seconds)
    provider = creer_fournisseur_recherche(settings, http_client)
    research = ResearchSession(provider, http_client, user_agent=settings.http_user_agent)
    return llm, http_client, research


# ferme les clients ouverts
async def fermer_dependances(llm: LLMClient, http_client: httpx.AsyncClient) -> None:
    await llm.aclose()
    await http_client.aclose()
