from dataclasses import dataclass
from urllib.parse import urljoin

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_fixed

from research_agent.core.exceptions import ToolExecutionError
from research_agent.tools.fetch.url_safety import Resolver, trouver_probleme_url, resoudre_domaine

# réglages pour le téléchargement des pages
DEFAULT_USER_AGENT = "Mozilla/5.0 (compatible; AutonomousResearchAgent/0.1; educational project)"
MAX_REDIRECTS = 5
MAX_BYTES = 3_000_000
ACCEPTED_CONTENT_TYPES = ("text/html", "application/xhtml+xml", "text/plain")
REDIRECT_CODES = {301, 302, 303, 307, 308}
TEMPORARY_ERROR_CODES = {429, 502, 503, 504}
MAX_TENTATIVES = 2


# erreur quand une page ne peut pas être lue
class FetchError(ToolExecutionError):
    def __init__(self, message: str, *, blocked: bool = False, http_status: int | None = None):
        super().__init__(message)
        self.blocked = blocked
        self.http_status = http_status


# une page téléchargée
@dataclass
class FetchedPage:
    requested_url: str
    final_url: str
    status_code: int
    content_type: str
    text: str


# erreur passagère, on pourra réessayer
class _TemporaryFetchError(Exception):
    pass


# on télécharge une page web en vérifiant chaque url
async def telecharger_page(
    url: str,
    client: httpx.AsyncClient,
    *,
    resolver: Resolver = resoudre_domaine,
    max_bytes: int = MAX_BYTES,
    user_agent: str = DEFAULT_USER_AGENT,
) -> FetchedPage:
    current_url = url
    # on suit les redirections nous-mêmes
    for _ in range(MAX_REDIRECTS + 1):
        try:
            # on vérifie l'url avant chaque requête
            problem = await trouver_probleme_url(current_url, resolver)
        except OSError:
            raise FetchError(f"Nom de domaine introuvable pour {current_url}") from None
        if problem:
            raise FetchError(f"URL refusée par sécurité : {problem}", blocked=True)

        try:
            status, headers, body = await _requete_get(current_url, client, max_bytes, user_agent)
        except _TemporaryFetchError as error:
            raise FetchError(f"Échec réseau après {MAX_TENTATIVES} tentatives : {error}") from None

        # redirection, on recommence avec la nouvelle url
        if status in REDIRECT_CODES and headers.get("location"):
            current_url = urljoin(current_url, headers["location"])
            continue
        if status >= 400:
            raise FetchError(f"Page inaccessible : HTTP {status}", http_status=status)

        # on accepte seulement le html et le texte
        content_type = headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type and content_type not in ACCEPTED_CONTENT_TYPES:
            raise FetchError(f"Type de contenu non pris en charge : {content_type}",
                             http_status=status)
        return FetchedPage(requested_url=url, final_url=current_url, status_code=status,
                           content_type=content_type or "text/html", text=body)

    raise FetchError(f"Trop de redirections (plus de {MAX_REDIRECTS})")


# on réessaie 2 fois si le serveur ne répond pas
@retry(
    stop=stop_after_attempt(MAX_TENTATIVES),
    wait=wait_fixed(1),
    retry=retry_if_exception_type(_TemporaryFetchError),
    reraise=True,
)
async def _requete_get(url: str, client: httpx.AsyncClient, max_bytes: int, user_agent: str):
    request_headers = {"User-Agent": user_agent,
                       "Accept": "text/html,application/xhtml+xml,text/plain;q=0.8"}
    try:
        async with client.stream("GET", url, headers=request_headers,
                                 follow_redirects=False) as response:
            if response.status_code in TEMPORARY_ERROR_CODES:
                raise _TemporaryFetchError(f"HTTP {response.status_code}")
            if response.status_code in REDIRECT_CODES or response.status_code >= 400:
                return response.status_code, response.headers, ""

            # on lit la page par morceaux pour limiter la taille
            chunks, size = [], 0
            async for chunk in response.aiter_bytes():
                size += len(chunk)
                if size > max_bytes:
                    raise FetchError(f"Page trop volumineuse (plus de {max_bytes // 1_000_000} Mo)")
                chunks.append(chunk)
            text = b"".join(chunks).decode(response.encoding or "utf-8", errors="replace")
            return response.status_code, response.headers, text
    except httpx.TimeoutException:
        raise _TemporaryFetchError("délai d'attente dépassé") from None
    except httpx.TransportError as error:
        raise _TemporaryFetchError(f"erreur réseau ({type(error).__name__})") from None
