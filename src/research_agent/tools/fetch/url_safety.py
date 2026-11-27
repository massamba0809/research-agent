import asyncio
import ipaddress
import socket
from collections.abc import Awaitable, Callable
from urllib.parse import urlsplit

# ce qu'on autorise pour les urls
ALLOWED_SCHEMES = {"http", "https"}
ALLOWED_PORTS = {None, 80, 443}
BLOCKED_HOST_SUFFIXES = (".localhost", ".local", ".internal", ".lan", ".home")

Resolver = Callable[[str], Awaitable[list[str]]]


# on cherche les adresses ip d'un nom de domaine
async def resoudre_domaine(host: str) -> list[str]:
    loop = asyncio.get_running_loop()
    infos = await loop.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    return sorted({info[4][0] for info in infos})


# on vérifie qu'une ip est bien publique
def est_ip_publique(ip_text: str) -> bool:
    address = ipaddress.ip_address(ip_text.split("%")[0])
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    return address.is_global and not address.is_multicast


# on renvoie le problème de l'url, ou None si elle est ok
async def trouver_probleme_url(url: str, resolver: Resolver = resoudre_domaine) -> str | None:
    parts = urlsplit(url.strip())
    if parts.scheme.lower() not in ALLOWED_SCHEMES:
        return f"schéma '{parts.scheme or 'absent'}' non autorisé (http/https uniquement)"
    if parts.username or parts.password:
        return "identifiants dans l'URL interdits"
    host = (parts.hostname or "").lower().rstrip(".")
    if not host:
        return "URL sans nom de domaine"
    if host == "localhost" or host.endswith(BLOCKED_HOST_SUFFIXES):
        return f"hôte local '{host}' interdit"
    try:
        port = parts.port
    except ValueError:
        return "port invalide"
    if port not in ALLOWED_PORTS:
        return f"port {port} non autorisé (80/443 uniquement)"

    # si l'hôte est déjà une ip on la garde
    try:
        ipaddress.ip_address(host)
        addresses = [host]
    except ValueError:
        addresses = await resolver(host)
        if not addresses:
            raise OSError(f"aucune adresse pour {host}")

    # si l'url pointe vers une ip privée on refuse
    for address in addresses:
        if not est_ip_publique(address):
            return f"'{host}' pointe vers une adresse non publique ({address})"
    return None
