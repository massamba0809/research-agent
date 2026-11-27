import re
import unicodedata
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from research_agent.core.state import FetchStatus, MissionStatus, StepStatus
from research_agent.llm.base import TokenUsage
from research_agent.planning.plan import Plan
from research_agent.planning.task import PlanTask
from research_agent.research.evidence import EvidenceRecord, SourceRecord

# dossier où on écrit les rapports
REPORTS_DIR = Path("reports")
AVERTISSEMENT_CITATION = "?"

# repère les citations comme [S1] ou [E2, S3]
CITATION = re.compile(r"\[([SE]\d+(?:\s*[,;]\s*[SE]\d+)*)\]")


# toutes les infos dont on a besoin pour écrire le rapport
@dataclass
class DonneesRapport:
    mission: str
    status: MissionStatus
    plan: Plan
    mission_id: uuid.UUID | None = None
    synthese: str | None = None
    error: str | None = None
    sources: list[SourceRecord] = field(default_factory=list)
    evidence: list[EvidenceRecord] = field(default_factory=list)
    evaluation_gaps: list[str] = field(default_factory=list)
    evaluations_done: int = 0
    iterations: int = 0
    tool_calls: int = 0
    searches_used: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    cost_usd: float | None = None
    elapsed_seconds: float = 0.0
    generated_at: datetime = field(default_factory=datetime.now)


# on fait un rapport seulement s'il y a quelque chose à montrer
def rapport_possible(donnees: DonneesRapport) -> bool:
    return donnees.plan.compter(StepStatus.DONE) > 0 or len(donnees.evidence) > 0


# construit tout le rapport en markdown
def construire_rapport(donnees: DonneesRapport) -> str:
    ids_valides = ids_citables(donnees)
    texte_synthese = ""
    if donnees.synthese is not None:
        texte_synthese = donnees.synthese
    # on signale les citations qui ne pointent vers rien
    synthese, citations_invalides = marquer_citations_invalides(texte_synthese, ids_valides)
    citations_invalides = trier_identifiants(set(citations_invalides) |
                                             citations_invalides_des_etapes(donnees, ids_valides))

    lignes = _lignes_entete(donnees)
    lignes += _lignes_synthese(donnees, synthese)
    lignes += _lignes_etapes(donnees, ids_valides)
    lignes += _lignes_limites(donnees, citations_invalides)
    lignes += _lignes_sources(donnees)
    lignes += _lignes_methodologie(donnees)
    return "\n".join(lignes).rstrip() + "\n"


# en-tête du rapport avec le statut de la mission
def _lignes_entete(donnees: DonneesRapport) -> list[str]:
    lignes = [
        "# Rapport de recherche",
        "",
        f"**Mission :** {donnees.mission}",
        "",
        f"- Statut : **{donnees.status}**",
        f"- Généré le : {donnees.generated_at:%Y-%m-%d %H:%M}",
    ]
    if donnees.mission_id:
        lignes.append(f"- Identifiant : `{donnees.mission_id}`")
    nb_lues = len(ids_sources_lues(donnees.sources))
    lignes.append(f"- Étapes réalisées : {donnees.plan.compter(StepStatus.DONE)}/{len(donnees.plan.tasks)}"
                  f" · sources lues : {nb_lues} · preuves vérifiées : {len(donnees.evidence)}")
    # si la mission n'est pas finie on prévient que c'est partiel
    if donnees.status != MissionStatus.COMPLETED:
        lignes += ["", f"> **Rapport partiel.** La mission ne s'est pas terminée normalement : "
                       f"{donnees.error or 'raison inconnue'}"]
    return lignes + [""]


# partie synthèse du rapport
def _lignes_synthese(donnees: DonneesRapport, synthese: str) -> list[str]:
    lignes = ["## Synthèse", ""]
    if synthese.strip():
        lignes.append(abaisser_titres(synthese.strip()))
    else:
        lignes.append("_Synthèse non rédigée. Les résultats des étapes ci-dessous sont présentés "
                      "tels quels._")
    return lignes + [""]


# une section pour chaque étape du plan
def _lignes_etapes(donnees: DonneesRapport, ids_valides: set[str]) -> list[str]:
    lignes = ["## Résultats par étape", ""]
    for task in donnees.plan.tasks:
        lignes += _lignes_une_etape(task, donnees.evidence, ids_valides)
    return lignes


# texte d'une étape avec ses preuves
def _lignes_une_etape(task: PlanTask, evidence: list[EvidenceRecord], ids_valides: set[str]) -> list[str]:
    ajout = ""
    if task.added_by_evaluation:
        ajout = " _(ajoutée par l'évaluation)_"
    lignes = [f"### {task.id} — {task.description}{ajout}", "",
              f"Statut : **{task.status}** · résultat attendu : {task.expected_result}", ""]
    if task.result:
        resultat, _ = marquer_citations_invalides(task.result, ids_valides)
        lignes += [abaisser_titres(resultat.strip(), niveau_min=4), ""]
    if task.error:
        lignes += [f"_Non réalisée : {task.error}_", ""]

    preuves = []
    for preuve in evidence:
        if preuve.task_id == task.id:
            preuves.append(preuve)
    if len(preuves) > 0:
        lignes += ["**Preuves vérifiées :**", ""]
        for preuve in preuves:
            lignes.append(f"- **{preuve.id}** [{preuve.source_id}] {preuve.claim}")
            lignes.append(f"  > « {nettoyer_citation(preuve.quote)} »")
        lignes.append("")
    return lignes


# liste des problèmes et des limites de la recherche
def _lignes_limites(donnees: DonneesRapport, citations_invalides: list[str]) -> list[str]:
    points = []
    for task in donnees.plan.tasks:
        if task.status == StepStatus.FAILED or task.status == StepStatus.SKIPPED:
            points.append(f"Étape {task.id} {task.status} : {task.error}")
    for lacune in donnees.evaluation_gaps:
        points.append(f"Lacune repérée par l'évaluation : {lacune}")
    if citations_invalides:
        points.append(f"Citations ne correspondant à aucune source lue ni preuve vérifiée "
                      f"(marquées {AVERTISSEMENT_CITATION}) : "
                      f"{', '.join(citations_invalides)}")
    if len(points) == 0:
        points.append("Aucune limite particulière signalée par le programme.")

    lignes = ["## Lacunes et limites", ""]
    for point in points:
        lignes.append(f"- {point}")
    lignes.append("")
    return lignes


# liste des sources, rangées selon si on a pu les lire
def _lignes_sources(donnees: DonneesRapport) -> list[str]:
    lues = []
    en_echec = []
    non_lues = []
    for source in donnees.sources:
        if source.fetch_status == FetchStatus.OK:
            lues.append(source)
        elif source.fetch_status == FetchStatus.FAILED or source.fetch_status == FetchStatus.BLOCKED:
            en_echec.append(source)
        elif source.fetch_status == FetchStatus.PENDING:
            non_lues.append(source)

    lignes = ["## Sources", ""]
    if len(lues) == 0:
        lignes.append("_Aucune source lue._")
    for source in lues:
        lignes.append(ligne_source_lue(source))
    if en_echec:
        lignes += ["", "Sources inaccessibles (non utilisées) :", ""]
        for source in en_echec:
            lignes.append(f"- [{source.id}] {source.url} — {source.error}")
    if non_lues:
        lignes += ["", f"_{len(non_lues)} autres résultats de recherche n'ont pas été lus._"]
    return lignes + [""]


# une ligne pour une source lue, avec lien et date
def ligne_source_lue(source: SourceRecord) -> str:
    titre = source.title
    if not titre:
        titre = source.domain
    date = ""
    if source.retrieved_at is not None:
        date = f" — consultée le {source.retrieved_at:%Y-%m-%d}"
    return f"- **[{source.id}]** [{titre}]({source.url}){date}"


# section méthodologie avec les chiffres de consommation
def _lignes_methodologie(donnees: DonneesRapport) -> list[str]:
    cout = "inconnu"
    if donnees.cost_usd is not None:
        cout = f"{donnees.cost_usd:.4f} $"
    return [
        "## Méthodologie et consommation",
        "",
        "Plan découpé en étapes, recherche web, lecture des pages et enregistrement de preuves "
        "dont la citation a été vérifiée dans le texte téléchargé. "
        f"Évaluations de la couverture : {donnees.evaluations_done}.",
        "",
        f"- Itérations : {donnees.iterations} · appels d'outils : {donnees.tool_calls} · "
        f"recherches web : {donnees.searches_used}",
        f"- Tokens : {donnees.usage.total_tokens} (dont {donnees.usage.cached_input_tokens} en cache) · "
        f"coût estimé : {cout} · durée : {donnees.elapsed_seconds:.0f} s",
        "",
    ]


# identifiants des sources bien lues
def ids_sources_lues(sources: list[SourceRecord]) -> set[str]:
    ids = set()
    for source in sources:
        if source.fetch_status == FetchStatus.OK:
            ids.add(source.id)
    return ids


# identifiants qu'on a le droit de citer
def ids_citables(donnees: DonneesRapport) -> set[str]:
    ids = ids_sources_lues(donnees.sources)
    for preuve in donnees.evidence:
        ids.add(preuve.id)
    return ids


# citations invalides trouvées dans les résultats des étapes
def citations_invalides_des_etapes(donnees: DonneesRapport, ids_valides: set[str]) -> set[str]:
    invalides = set()
    for task in donnees.plan.tasks:
        if task.result:
            _, invalides_etape = marquer_citations_invalides(task.result, ids_valides)
            invalides.update(invalides_etape)
    return invalides


# ajoute un symbole à côté des citations inconnues
def marquer_citations_invalides(texte: str, ids_valides: set[str]) -> tuple[str, list[str]]:
    invalides = set()
    morceaux = []
    position = 0
    # on reconstruit le texte morceau par morceau
    for match in CITATION.finditer(texte):
        identifiants = []
        for source_id in re.split(r"[,;]", match.group(1)):
            source_id = source_id.strip()
            if source_id in ids_valides:
                identifiants.append(source_id)
            else:
                identifiants.append(f"{source_id} {AVERTISSEMENT_CITATION}")
                invalides.add(source_id)
        morceaux.append(texte[position:match.start()])
        morceaux.append("[" + ", ".join(identifiants) + "]")
        position = match.end()
    morceaux.append(texte[position:])
    return "".join(morceaux), trier_identifiants(invalides)


# trie les identifiants, S2 avant S10
def trier_identifiants(identifiants: set[str]) -> list[str]:
    return sorted(identifiants, key=cle_de_tri_identifiant)


def cle_de_tri_identifiant(identifiant: str) -> tuple[str, int]:
    return identifiant[0], int(identifiant[1:])


# décale les titres markdown pour qu'ils restent sous nos sections
def abaisser_titres(texte: str, niveau_min: int = 3) -> str:
    lignes = []
    for ligne in texte.split("\n"):
        match = re.match(r"^(#{1,6})\s+(.*)$", ligne)
        if match:
            niveau = min(6, len(match.group(1)) + niveau_min - 1)
            ligne = "#" * niveau + " " + match.group(2)
        lignes.append(ligne)
    return "\n".join(lignes)


# met la citation sur une seule ligne
def nettoyer_citation(quote: str) -> str:
    return " ".join(quote.split())


# écrit le rapport dans un fichier .md
def ecrire_rapport(markdown: str, donnees: DonneesRapport, dossier: Path = REPORTS_DIR) -> Path:
    dossier.mkdir(parents=True, exist_ok=True)
    if donnees.mission_id is not None:
        prefixe = str(donnees.mission_id)[:8]
    else:
        prefixe = f"{donnees.generated_at:%Y%m%d-%H%M%S}"
    chemin = dossier / f"{prefixe}_{slugifier(donnees.mission)}.md"
    chemin.write_text(markdown, encoding="utf-8")
    return chemin


# transforme le texte de la mission en nom de fichier
def slugifier(texte: str, longueur_max: int = 50) -> str:
    sans_accents = unicodedata.normalize("NFKD", texte).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", sans_accents.lower()).strip("-")
    return slug[:longueur_max].rstrip("-") or "mission"
