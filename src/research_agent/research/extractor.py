import re
import unicodedata

from bs4 import BeautifulSoup

# balises qu'on supprime car ce n'est pas du contenu
NOISE_TAGS = ["script", "style", "noscript", "iframe", "svg", "canvas", "template",
              "nav", "footer", "header", "aside", "form", "button", "select"]
# balises après lesquelles on va à la ligne
BLOCK_TAGS = ["p", "div", "li", "tr", "section", "article", "blockquote", "pre",
              "h1", "h2", "h3", "h4", "h5", "h6", "dd", "dt", "figcaption", "td", "th"]
_HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden", re.IGNORECASE)

# phrases typiques d'une tentative d'injection de prompt
INJECTION_PATTERNS = [
    r"ignore\s+(all\s+|any\s+)?(the\s+)?(previous|prior|above|earlier)\s+(instructions|prompts|messages)",
    r"disregard\s+(all\s+|the\s+)?(previous|prior|above)",
    r"ignore[rsz]?\s+(toutes\s+)?(les\s+)?(instructions|consignes)\s+(précédentes|ci-dessus)",
    r"you\s+are\s+now\s+",
    r"tu\s+es\s+(maintenant|désormais)\s+",
    r"(reveal|print|show)\s+(your\s+)?(system\s+prompt|api\s+key|instructions)",
    r"system\s+prompt",
    r"prompt\s+système",
    r"new\s+instructions\s*:",
    r"nouvelles\s+instructions\s*:",
    r"<\|im_start\|>|<\|system\|>",
]
_INJECTION_REGEX = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


# transforme une page html en texte simple
def extraire_texte_html(html: str) -> tuple[str | None, str]:
    soup = BeautifulSoup(html, "html.parser")
    title = _extraire_titre(soup)

    # on enlève le bruit et les éléments cachés
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    for tag in soup.find_all(style=_HIDDEN_STYLE):
        tag.decompose()
    for tag in soup.find_all(attrs={"hidden": True}):
        tag.decompose()
    for tag in soup.find_all(attrs={"aria-hidden": "true"}):
        tag.decompose()

    # on prend la partie principale de la page si elle existe
    root = soup.find("main") or soup.find("article") or soup.body or soup

    for line_break in root.find_all("br"):
        line_break.replace_with("\n")
    for block in root.find_all(BLOCK_TAGS):
        block.append("\n")

    return title, nettoyer_texte(root.get_text())


# cherche le titre de la page
def _extraire_titre(soup: BeautifulSoup) -> str | None:
    if soup.title and soup.title.string:
        return " ".join(soup.title.string.split())
    og_title = soup.find("meta", property="og:title")
    if og_title and og_title.get("content"):
        return og_title["content"].strip()
    h1 = soup.find("h1")
    return " ".join(h1.get_text().split()) if h1 else None


# enlève les espaces en trop et les lignes répétées
def nettoyer_texte(text: str) -> str:
    lines: list[str] = []
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if line and (not lines or lines[-1] != line):
            lines.append(line)
    return "\n".join(lines)


# repère les passages suspects, 3 maximum
def detecter_injection_prompt(text: str) -> list[str]:
    found = []
    for match in _INJECTION_REGEX.finditer(text):
        # on garde un peu de texte autour du passage trouvé
        start = max(0, match.start() - 40)
        found.append(text[start:match.end() + 40].replace("\n", " "))
        if len(found) >= 3:
            break
    return found


# enlève les accents d'un texte
def retirer_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


# garde les lignes qui contiennent le plus de mots de la requête
def trouver_passages_pertinents(text: str, query: str, max_chars: int = 3_000) -> list[str]:
    terms = {retirer_accents(word) for word in re.findall(r"\w+", query.lower()) if len(word) >= 3}
    if not terms:
        return []

    scored = []
    # on donne un score à chaque ligne
    for position, line in enumerate(text.split("\n")):
        if len(line) < 40:
            continue
        words = re.findall(r"\w+", retirer_accents(line.lower()))
        score = sum(1 for word in words if word in terms)
        if score > 0:
            scored.append((score, position, line))

    # on prend les meilleures lignes sans dépasser la limite
    selected, total = [], 0
    for score, position, line in sorted(scored, key=lambda item: (-item[0], item[1])):
        if total + len(line) > max_chars:
            continue
        selected.append((position, line))
        total += len(line)
    # on remet les lignes dans l'ordre de la page
    return [line for _, line in sorted(selected)]
