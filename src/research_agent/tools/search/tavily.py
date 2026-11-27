import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from research_agent.tools.search.base import SearchError, SearchProvider, SearchResult

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
MAX_TENTATIVES = 2

# erreurs de quota spécifiques à tavily
QUOTA_ERRORS = {
    432: "limite du plan ou de la clé Tavily atteinte",
    433: "limite de paiement à l'usage Tavily atteinte",
    434: "capacité Tavily dépassée, réessayer plus tard",
}


# erreur passagère, on pourra réessayer
class _TemporarySearchError(Exception):
    pass


# recherche web avec l'api tavily
class TavilySearchProvider(SearchProvider):
    name = "tavily"

    def __init__(self, api_key: str, http_client: httpx.AsyncClient) -> None:
        self._http = http_client
        self._headers = {"Authorization": f"Bearer {api_key}"}

    # on lance une recherche et on garde les résultats
    async def search(self, query: str, max_results: int) -> list[SearchResult]:
        body = {
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
            "include_raw_content": False,
        }
        try:
            data = await self._post_once(body)
        except _TemporarySearchError as error:
            raise SearchError(f"Recherche impossible après {MAX_TENTATIVES} tentatives : {error}") from None
        # on ignore les résultats sans url
        return [
            SearchResult(
                title=item.get("title") or item["url"],
                url=item["url"],
                snippet=item.get("content") or "",
                score=item.get("score"),
                published_date=item.get("published_date"),
            )
            for item in data.get("results") or []
            if item.get("url")
        ]

    # on réessaie 2 fois si tavily ne répond pas
    @retry(
        stop=stop_after_attempt(MAX_TENTATIVES),
        wait=wait_exponential(multiplier=1, max=10),
        retry=retry_if_exception_type(_TemporarySearchError),
        reraise=True,
    )
    async def _post_once(self, body: dict) -> dict:
        try:
            response = await self._http.post(TAVILY_SEARCH_URL, json=body, headers=self._headers)
        except httpx.TimeoutException:
            raise _TemporarySearchError("délai dépassé") from None
        except httpx.TransportError as error:
            raise _TemporarySearchError(f"erreur réseau ({type(error).__name__})") from None

        # on regarde le code http pour savoir quoi faire
        status = response.status_code
        if status == 401:
            raise SearchError("Clé Tavily refusée (401) : vérifier TAVILY_API_KEY dans .env.")
        if status in QUOTA_ERRORS:
            raise SearchError(f"Recherche impossible : {QUOTA_ERRORS[status]}.")
        if status == 429 or status >= 500:
            raise _TemporarySearchError(f"HTTP {status}")
        if status >= 400:
            raise SearchError(f"Requête refusée par Tavily (HTTP {status}) : {response.text[:300]}")
        try:
            return response.json()
        except ValueError:
            raise SearchError("Réponse Tavily illisible (pas du JSON).") from None
