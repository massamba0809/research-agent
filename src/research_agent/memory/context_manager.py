import json

from research_agent.core.state import StepStatus
from research_agent.llm.base import Message
from research_agent.planning.plan import Plan
from research_agent.planning.task import PlanTask
from research_agent.research.engine import ResearchSession

# tailles max pour ne pas surcharger le prompt
MAX_DEPENDENCY_RESULT_CHARS = 2_500
MAX_SYNTHESIS_RESULT_CHARS = 3_500
MAX_LISTED_SOURCES = 20
MAX_EVALUATION_RESULT_CHARS = 1_500

# réglages pour compacter la conversation
TAILLE_MAX_CONVERSATION = 40_000
TOURS_GARDES_INTACTS = 2
SEUIL_COMPACTION = 1_500
MARQUEUR_COMPACTE = "[résultat compacté]"


# on construit la consigne envoyée pour une étape
def construire_consigne_etape(
    plan: Plan,
    task: PlanTask,
    research: ResearchSession | None = None,
    *,
    iterations_budget: int | None = None,
    searches_left: int | None = None,
) -> str:
    lignes = _lignes_mission_et_etape(plan, task)
    lignes += _lignes_resultats_dependances(plan, task)
    if research:
        lignes += _lignes_sources_deja_lues(research)
    if iterations_budget is not None:
        lignes += _lignes_budget(iterations_budget, searches_left)
    lignes += [
        "",
        "Réponds avec le résultat de cette étape seulement, de façon CONCISE (300 mots "
        "maximum, points essentiels, pas d'introduction). Indique clairement ce qui est "
        "vérifié par un outil et ce qui ne l'est pas.",
    ]
    return "\n".join(lignes)


# on rappelle la mission, le plan et l'étape en cours
def _lignes_mission_et_etape(plan: Plan, task: PlanTask) -> list[str]:
    lignes = [f"MISSION GLOBALE : {plan.mission}", "", "PLAN :"]
    for autre_tache in plan.tasks:
        lignes.append(f"- {autre_tache.id} : {autre_tache.description}")
    lignes += [
        "",
        f"TU TRAITES UNIQUEMENT L'ÉTAPE {task.id} : {task.description}",
        f"Résultat attendu : {task.expected_result}",
    ]
    return lignes


# on ajoute les résultats des étapes dont on dépend
def _lignes_resultats_dependances(plan: Plan, task: PlanTask) -> list[str]:
    if not task.depends_on:
        return []
    lignes = ["", "RÉSULTATS DES ÉTAPES PRÉCÉDENTES DONT TU DÉPENDS :"]
    for dependance_id in task.depends_on:
        dependance = plan.trouver_tache(dependance_id)
        lignes.append(f"[{dependance.id}] {tronquer(dependance.result or '', MAX_DEPENDENCY_RESULT_CHARS)}")
    return lignes


# on liste les sources déjà lues pour les réutiliser
def _lignes_sources_deja_lues(research: ResearchSession) -> list[str]:
    sources = research.sources_consultees()
    if not sources:
        return []
    lignes = ["", "SOURCES DÉJÀ LUES PENDANT LA MISSION (réutilisables avec extract_content) :"]
    for source in sources[:MAX_LISTED_SOURCES]:
        lignes.append(f"- [{source.id}] {source.title or ''} — {source.url}")
    return lignes


# on indique au modèle le budget qu'il lui reste
def _lignes_budget(iterations_budget: int, searches_left: int | None) -> list[str]:
    lignes = [
        "",
        f"BUDGET DE CETTE ÉTAPE : {iterations_budget} itérations. Une itération = une réponse "
        "de ta part, qui peut contenir PLUSIEURS appels d'outils à la fois (ex. lire 2 pages "
        "en parallèle, enregistrer plusieurs preuves en parallèle). À la dernière itération, "
        "les outils sont retirés : enregistre tes preuves AVANT.",
    ]
    if searches_left is not None:
        lignes.append(f"Recherches web restantes pour TOUTE la mission : {searches_left}. "
                      "Privilégie la lecture des sources déjà trouvées plutôt que de nouvelles recherches.")
    return lignes


# on construit la consigne pour le rapport final
def construire_consigne_synthese(plan: Plan, research: ResearchSession | None = None,
                                lacunes: list[str] | None = None) -> str:
    lignes = [f"MISSION : {plan.mission}", "", "RÉSULTATS DES ÉTAPES :"]
    for task in plan.tasks:
        lignes += _lignes_etape_pour_synthese(task, research)
    if lacunes:
        lignes += _lignes_lacunes(lacunes)

    instruction = ("Rédige la réponse finale à la mission à partir de ces résultats uniquement. "
                   "Signale les étapes non réalisées et les informations non vérifiées.")
    # s'il y a des sources on demande de les citer
    if research is not None:
        lignes += _lignes_sources_citables(research)
        instruction = instruction + (" Cite les sources avec leur identifiant [S#], uniquement parmi "
                                     "la liste ci-dessus. Les affirmations appuyées par une PREUVE "
                                     "sont les plus fiables.")
    lignes.append("")
    lignes.append(instruction)
    return "\n".join(lignes)


# résultat et preuves d'une étape pour la synthèse
def _lignes_etape_pour_synthese(task: PlanTask, research: ResearchSession | None) -> list[str]:
    lignes = []
    if task.result:
        resultat = tronquer(task.result, MAX_SYNTHESIS_RESULT_CHARS)
        lignes.append(f"\n[{task.id}] {task.description}\n{resultat}")
    else:
        lignes.append(f"\n[{task.id}] {task.description}\n(non réalisée : {task.error})")

    # on ajoute les preuves trouvées pour cette étape
    if research is not None:
        for preuve in research.preuves_de_etape(task.id):
            citation = tronquer(preuve.quote, 300)
            lignes.append(f"  PREUVE {preuve.id} [{preuve.source_id}] {preuve.claim} "
                          f"— citation : « {citation} »")
    return lignes


# on liste les lacunes trouvées par l'évaluation
def _lignes_lacunes(lacunes: list[str]) -> list[str]:
    lignes = ["", "LACUNES REPÉRÉES PAR L'ÉVALUATION (avant les étapes complémentaires "
                  "éventuelles : vérifie si elles ont été comblées) :"]
    for lacune in lacunes:
        lignes.append(f"- {lacune}")
    return lignes


# liste des sources que le modèle a le droit de citer
def _lignes_sources_citables(research: ResearchSession) -> list[str]:
    lignes = ["", "SOURCES CONSULTÉES (les seules que tu peux citer) :"]
    sources = research.sources_consultees()
    if len(sources) == 0:
        lignes.append("(aucune)")
    for source in sources:
        titre = source.title
        if titre is None:
            titre = ""
        lignes.append(f"- [{source.id}] {titre} — {source.url}")
    return lignes


# on coupe un texte trop long
def tronquer(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    debut_du_texte = text[:max_chars]
    return debut_du_texte + " …[tronqué]"


# on construit la consigne pour évaluer la mission
def construire_consigne_evaluation(
    plan: Plan,
    research: ResearchSession | None = None,
    *,
    max_nouvelles_taches: int,
    iterations_restantes: int | None = None,
    recherches_restantes: int | None = None,
) -> str:
    lignes = [f"MISSION : {plan.mission}", "", "ÉTAPES :"]
    for task in plan.tasks:
        lignes += _lignes_etape_pour_evaluation(task, research)
    if research:
        lignes.append(f"\nSources lues : {len(research.sources_consultees())} | "
                      f"preuves vérifiées : {len(research.evidence)}")
    lignes += ["", f"BUDGET : tu peux proposer au plus {max_nouvelles_taches} étape(s) complémentaire(s)."]
    if iterations_restantes is not None:
        lignes.append(f"Itérations restantes pour toute la mission : {iterations_restantes}.")
    if recherches_restantes is not None:
        lignes.append(f"Recherches web restantes : {recherches_restantes}.")
    lignes += ["", "Évalue la couverture de la mission et rends ton verdict."]
    return "\n".join(lignes)


# résumé d'une étape pour l'évaluation
def _lignes_etape_pour_evaluation(task: PlanTask, research: ResearchSession | None) -> list[str]:
    lignes = [f"\n[{task.id}] ({task.status}) {task.description}",
              f"Résultat attendu : {task.expected_result}"]
    if task.status == StepStatus.DONE:
        lignes.append(f"Résultat : {tronquer(task.result or '', MAX_EVALUATION_RESULT_CHARS)}")
    else:
        lignes.append(f"Non réalisée : {task.error}")
    if research:
        nb_preuves = len(research.preuves_de_etape(task.id))
        lignes.append(f"Preuves vérifiées pour cette étape : {nb_preuves}")
    return lignes


# on raccourcit les vieux résultats d'outils trop longs
def compacter_anciens_resultats(
    messages: list[Message],
    tours_gardes: int = TOURS_GARDES_INTACTS,
    seuil: int = SEUIL_COMPACTION,
    taille_max: int = TAILLE_MAX_CONVERSATION,
) -> int:
    if taille_conversation(messages) <= taille_max:
        return 0
    # on repère les réponses de l'assistant
    positions_assistant = []
    for position in range(len(messages)):
        if messages[position].role == "assistant":
            positions_assistant.append(position)
    if len(positions_assistant) < tours_gardes:
        return 0

    # on ne touche pas aux derniers tours
    limite = positions_assistant[len(positions_assistant) - tours_gardes]
    noms_outils = _noms_outils_par_appel(messages)

    # on remplace chaque gros résultat par un résumé
    economise = 0
    for position in range(limite):
        message = messages[position]
        if not _doit_etre_compacte(message, seuil):
            continue
        nom_outil = "outil"
        if message.tool_call_id in noms_outils:
            nom_outil = noms_outils[message.tool_call_id]
        resume = resumer_resultat_outil(nom_outil, message.content)
        economise = economise + len(message.content) - len(resume)
        messages[position] = Message(role="tool", tool_call_id=message.tool_call_id, content=resume)
    return economise


# nombre total de caractères dans la conversation
def taille_conversation(messages: list[Message]) -> int:
    total = 0
    for message in messages:
        if message.content is not None:
            total = total + len(message.content)
    return total


# on retrouve le nom de l'outil pour chaque appel
def _noms_outils_par_appel(messages: list[Message]) -> dict[str, str]:
    noms = {}
    for message in messages:
        for appel in message.tool_calls:
            noms[appel.id] = appel.name
    return noms


# on compacte seulement les gros résultats d'outils
def _doit_etre_compacte(message: Message, seuil: int) -> bool:
    if message.role != "tool" or message.content is None:
        return False
    if message.content.startswith(MARQUEUR_COMPACTE):
        return False
    return len(message.content) > seuil


# on fait un petit résumé du résultat d'un outil
def resumer_resultat_outil(nom_outil: str, contenu: str) -> str:
    output = lire_output_json(contenu)

    # pour une recherche on garde juste la liste des liens
    if nom_outil == "web_search" and output.get("results"):
        lignes = [f"{MARQUEUR_COMPACTE} web_search, sources trouvées :"]
        for resultat in output["results"]:
            titre = resultat.get("title")
            if titre is None:
                titre = ""
            lignes.append(f"- [{resultat.get('source_id')}] {titre} — {resultat.get('url')}")
        return "\n".join(lignes)

    # pour une page lue on garde juste sa source
    source_id = output.get("source_id")
    if source_id:
        titre = output.get("title")
        if titre is None:
            titre = ""
        return (f"{MARQUEUR_COMPACTE} {nom_outil} [{source_id}] « {titre} » : contenu déjà lu, retiré "
                f"pour alléger la conversation. Pour retrouver un passage : "
                f"extract_content(source_id='{source_id}', query=...).")

    return f"{MARQUEUR_COMPACTE} {nom_outil} : {contenu[:300]} …"


# on lit le champ output du json de l'outil
def lire_output_json(contenu: str) -> dict:
    try:
        donnees = json.loads(contenu)
    except json.JSONDecodeError:
        return {}
    if not isinstance(donnees, dict):
        return {}
    output = donnees.get("output")
    if not isinstance(output, dict):
        return {}
    return output
