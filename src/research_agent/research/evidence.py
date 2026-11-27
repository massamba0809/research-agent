import re
import unicodedata
from datetime import UTC, datetime
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field

from research_agent.core.state import FetchStatus

# paramètres de pistage à enlever des url
TRACKING_PARAMETERS = re.compile(r"^(utm_.*|fbclid|gclid|mc_cid|mc_eid|ref_src)$", re.IGNORECASE)


# met une url sous une forme standard pour éviter les doublons
def normaliser_url(url: str) -> str:
    parts = urlsplit(url.strip())
    scheme = parts.scheme.lower()
    host = (parts.hostname or "").lower()
    port = parts.port if parts.port not in (None, 80, 443) else None
    netloc = f"{host}:{port}" if port else host
    path = parts.path.rstrip("/") or ""
    # on garde les paramètres sauf ceux de pistage
    query_items = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True)
                   if not TRACKING_PARAMETERS.match(k)]
    query = urlencode(sorted(query_items))
    return urlunsplit((scheme, netloc, path, query, ""))


# donne le domaine sans le www
def extraire_domaine(url: str) -> str:
    host = (urlsplit(url).hostname or "").lower()
    return host.removeprefix("www.")


# simplifie un texte pour pouvoir comparer deux textes
def normaliser_pour_comparaison(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    # on remplace les apostrophes, guillemets et tirets spéciaux
    text = re.sub(r"[‘’ʼ`´]", "'", text)
    text = re.sub(r"[“”«»„]", '"', text)
    text = re.sub(r"[‐‑‒–—]", "-", text)
    return " ".join(text.split())


# vrai si la citation se trouve dans le texte de la page
def citation_presente_dans_texte(quote: str, text: str) -> bool:
    normalized_quote = normaliser_pour_comparaison(quote).strip(' ."\'…')
    return bool(normalized_quote) and normalized_quote in normaliser_pour_comparaison(text)


# une source trouvée pendant la recherche
class SourceRecord(BaseModel):
    id: str
    url: str
    normalized_url: str
    domain: str
    title: str | None = None
    origin: str = "search"
    search_snippet: str | None = None
    fetch_status: FetchStatus = FetchStatus.PENDING
    http_status: int | None = None
    final_url: str | None = None
    error: str | None = None
    retrieved_at: datetime | None = None
    char_count: int = 0
    content_hash: str | None = None
    suspicious_passages: list[str] = Field(default_factory=list)
    found_by_task: str | None = None


# une preuve : une affirmation avec sa citation
class EvidenceRecord(BaseModel):
    id: str
    source_id: str
    task_id: str | None = None
    claim: str
    quote: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
