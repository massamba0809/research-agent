import asyncio
import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from research_agent.core.agent_loop import (
    DEFAULT_SYSTEM_PROMPT,
    AgentLimits,
    lancer_boucle_agent,
    secondes_restantes,
)
from research_agent.core.events import AgentEvent, EventHandler, EventType, emettre_evenement
from research_agent.core.exceptions import LLMError, LLMResponseError, MissionNotResumableError
from research_agent.core.state import STATUTS_TERMINAUX, MissionStatus, StepStatus, valider_transition
from research_agent.llm.base import LLMClient, Message, TokenUsage
from research_agent.memory.context_manager import construire_consigne_etape, construire_consigne_synthese
from research_agent.planning.evaluator import MAX_TACHES_PAR_EVALUATION, evaluer_mission
from research_agent.planning.plan import (
    Plan,
    ajouter_taches,
    demarrer_tache,
    marquer_tache_echouee,
    prochaine_tache,
    remettre_taches_en_attente,
    sauter_taches_restantes,
    terminer_tache,
)
from research_agent.planning.planner import creer_plan
from research_agent.reporting.report_generator import (
    DonneesRapport,
    construire_rapport,
    ecrire_rapport,
    rapport_possible,
)
from research_agent.planning.task import PlanTask
from research_agent.research.engine import RESEARCH_SYSTEM_PROMPT, ResearchSession
from research_agent.research.evidence import EvidenceRecord, SourceRecord
from research_agent.tools.executor import ToolBudget
from research_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

# au moins 2 tours de boucle pour chaque étape
MIN_ITERATIONS_PAR_ETAPE = 2

# statuts d'une mission coupée en plein travail
STATUTS_ABANDONNES = {MissionStatus.PLANNING, MissionStatus.RUNNING, MissionStatus.EVALUATING}

# consigne pour écrire la réponse finale
SYNTHESIS_SYSTEM_PROMPT = """Tu rédiges la réponse finale d'une mission de recherche.
Tu t'appuies UNIQUEMENT sur les résultats d'étapes fournis. N'ajoute aucun fait nouveau.
Structure ta réponse avec des titres. Signale clairement les lacunes et ce qui n'est pas vérifié.
Ne termine PAS par une liste des sources : le programme l'ajoute au rapport.
Réponds dans la langue de la mission."""


# compte ce qui se passe pendant l'étape en cours
@dataclass
class TaskProgress:
    iterations: int = 0
    tool_calls: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)

    # on met a jour les compteurs selon l'événement
    def noter_evenement(self, event: AgentEvent) -> None:
        if event.type == EventType.ITERATION_STARTED:
            self.iterations += 1
        elif event.type == EventType.TOOL_CALL:
            self.tool_calls += 1
        elif event.type == EventType.LLM_RESPONSE:
            self.usage = self.usage.ajouter(TokenUsage(
                input_tokens=event.payload["input_tokens"],
                output_tokens=event.payload["output_tokens"],
                cached_input_tokens=event.payload.get("cached_input_tokens", 0),
            ))


# tout l'etat d'une mission, sauvegardé en base
@dataclass
class MissionState:
    mission: str
    limits: AgentLimits
    budget: ToolBudget
    max_iterations_per_task: int = 8
    max_evaluations: int = 1
    evaluations_done: int = 0
    evaluation_gaps: list[str] = field(default_factory=list)
    status: MissionStatus = MissionStatus.PENDING
    plan: Plan | None = None
    iterations: int = 0
    tool_calls: int = 0
    usage: TokenUsage = field(default_factory=TokenUsage)
    final_answer: str | None = None
    error: str | None = None
    cost_usd: float | None = None
    mission_id: uuid.UUID | None = None
    report_path: str | None = None
    elapsed_before: float = 0.0
    run_started_at: float = field(default_factory=time.monotonic)
    etape_en_cours: TaskProgress | None = None

    # l'heure où on doit arrêter la mission
    def calculer_heure_limite(self) -> float:
        heure_limite = self.run_started_at + self.limits.timeout_seconds - self.elapsed_before
        return heure_limite

    # temps total passé sur la mission
    def secondes_ecoulees(self) -> float:
        return self.elapsed_before + (time.monotonic() - self.run_started_at)


# les objets dont la mission a besoin
@dataclass
class Dependances:
    llm: LLMClient
    registry: ToolRegistry
    research: ResearchSession | None = None
    store: Any = None
    handlers: list[EventHandler] = field(default_factory=list)
    reports_dir: Path | None = None


# ce qu'on renvoie à la fin de la mission
class MissionResult(BaseModel):
    mission_id: uuid.UUID | None = None
    mission: str
    status: MissionStatus
    plan: Plan | None = None
    final_answer: str | None = None
    error: str | None = None
    iterations: int
    tool_calls: int
    searches_used: int
    usage: TokenUsage
    cost_usd: float | None = None
    report_path: str | None = None
    sources: list[SourceRecord] = []
    evidence: list[EvidenceRecord] = []


# lance une nouvelle mission depuis le début
async def lancer_mission(
    mission: str,
    llm: LLMClient,
    registry: ToolRegistry,
    limits: AgentLimits,
    *,
    max_iterations_per_task: int = 8,
    max_evaluations: int = 1,
    handlers: list[EventHandler] | None = None,
    research: ResearchSession | None = None,
    store: Any = None,
    reports_dir: Path | None = None,
) -> MissionResult:
    state = MissionState(mission=mission, limits=limits,
                         budget=ToolBudget(max_searches=limits.max_searches),
                         max_iterations_per_task=max_iterations_per_task,
                         max_evaluations=max_evaluations)
    # on crée la mission en base si on a un store
    if store is not None:
        state.mission_id = await store.creer_mission(state)
    deps = creer_dependances(llm, registry, handlers, research, store, reports_dir)
    return await executer_mission(state, deps)


# reprend une mission qui a été coupée
async def reprendre_mission(
    state: MissionState,
    llm: LLMClient,
    registry: ToolRegistry,
    *,
    handlers: list[EventHandler] | None = None,
    research: ResearchSession | None = None,
    store: Any = None,
    reports_dir: Path | None = None,
) -> MissionResult:
    if state.status in STATUTS_TERMINAUX:
        raise MissionNotResumableError(
            f"Mission terminée ({state.status}) : il n'y a rien à reprendre.")
    # les étapes en cours repartent en attente
    if state.plan:
        remettre_taches_en_attente(state.plan)
    deps = creer_dependances(llm, registry, handlers, research, store, reports_dir)
    return await executer_mission(state, deps, reprise=True)


# regroupe les dépendances et ajoute le handler du store
def creer_dependances(llm, registry, handlers, research, store, reports_dir=None) -> Dependances:
    tous_les_handlers = []
    if handlers is not None:
        for handler in handlers:
            tous_les_handlers.append(handler)
    if store is not None:
        tous_les_handlers.append(store.enregistrer_evenement)
    return Dependances(llm=llm, registry=registry, research=research, store=store,
                       handlers=tous_les_handlers, reports_dir=reports_dir)


# déroulement complet d'une mission
async def executer_mission(state: MissionState, deps: Dependances, reprise: bool = False) -> MissionResult:
    identifiant = None
    if state.mission_id is not None:
        identifiant = str(state.mission_id)
    signaler(deps, EventType.MISSION_STARTED, {"mission_id": identifiant, "resumed": reprise})
    try:
        if reprise and state.status in STATUTS_ABANDONNES:
            changer_statut_mission(state, deps, MissionStatus.PAUSED)

        # pas encore de plan donc on le crée d'abord
        if state.plan is None:
            erreur = await planifier_mission(state, deps)
            if erreur:
                return await terminer_mission(state, deps, MissionStatus.FAILED, error=erreur)

        changer_statut_mission(state, deps, MissionStatus.RUNNING)
        await sauvegarder(state, deps)
        message_arret = await executer_etapes(state, deps)

        # on évalue puis on refait des étapes si besoin
        while message_arret is None and peut_evaluer(state, deps.llm):
            nombre_ajoutees = await evaluer_progression(state, deps)
            await sauvegarder(state, deps)
            if nombre_ajoutees == 0:
                break
            message_arret = await executer_etapes(state, deps)

        return await produire_synthese(state, deps, message_arret)

    # mission coupée (ctrl+c) donc on met en pause
    except asyncio.CancelledError:
        await gerer_interruption(state, deps)
        raise


# demande un plan au LLM
async def planifier_mission(state: MissionState, deps: Dependances) -> str | None:
    changer_statut_mission(state, deps, MissionStatus.PLANNING)
    try:
        plan, usage = await asyncio.wait_for(creer_plan(state.mission, deps.llm),
                                             timeout=secondes_restantes(state.calculer_heure_limite()))
    except TimeoutError:
        return "Temps maximal atteint pendant la planification."
    except LLMError as error:
        return f"Planification impossible : {error}"
    state.plan = plan
    state.usage = state.usage.ajouter(usage)
    signaler(deps, EventType.PLAN_CREATED, {"tasks": [
        t.model_dump(include={"id", "description", "expected_result", "depends_on"})
        for t in plan.tasks
    ]})
    return None


# exécute les étapes une par une jusqu'à la fin du plan
async def executer_etapes(state: MissionState, deps: Dependances) -> str | None:
    while True:
        task = prochaine_tache(state.plan)
        if task is None:
            return None
        limites, message_arret = calculer_limites_restantes(state, deps.llm)
        # si le budget est fini on arrête la mission
        if limites is None:
            signaler(deps, EventType.LIMIT_REACHED, {"message": message_arret})
            sauter_taches_restantes(state.plan, message_arret)
            return message_arret
        await executer_une_etape(state, deps, task, limites)
        # on sauvegarde en base après chaque étape
        await sauvegarder(state, deps)


# lance la boucle de l'agent sur une seule étape
async def executer_une_etape(state: MissionState, deps: Dependances, task: PlanTask,
                             limites: AgentLimits) -> None:
    demarrer_tache(task)
    signaler(deps, EventType.TASK_STARTED, {"task_id": task.id, "description": task.description})
    if deps.research:
        deps.research.current_task_id = task.id

    # avec la recherche web on utilise un autre prompt
    if deps.research is not None:
        prompt_systeme = RESEARCH_SYSTEM_PROMPT
        recherches_restantes = state.budget.recherches_restantes
    else:
        prompt_systeme = DEFAULT_SYSTEM_PROMPT
        recherches_restantes = None

    consigne = construire_consigne_etape(
        state.plan, task, deps.research,
        iterations_budget=limites.max_iterations,
        searches_left=recherches_restantes,
    )

    # on compte aussi ce qui se passe pendant l'étape
    state.etape_en_cours = TaskProgress()
    handlers_de_l_etape = list(deps.handlers)
    handlers_de_l_etape.append(state.etape_en_cours.noter_evenement)

    resultat = await lancer_boucle_agent(
        consigne, deps.llm, deps.registry, limites,
        system_prompt=prompt_systeme,
        handlers=handlers_de_l_etape,
        budget=state.budget,
        task_id=task.id,
    )
    state.etape_en_cours = None

    # on ajoute les compteurs de l'étape à la mission
    state.iterations += resultat.iterations
    state.tool_calls += resultat.tool_calls
    state.usage = state.usage.ajouter(resultat.usage)
    # l'étape est réussie seulement si on a une réponse
    if resultat.status == MissionStatus.COMPLETED and resultat.final_answer:
        terminer_tache(task, resultat.final_answer)
    else:
        marquer_tache_echouee(task, resultat.error or f"arrêt : {resultat.stop_reason}")
    signaler(deps, EventType.TASK_FINISHED, {
        "task_id": task.id, "status": task.status, "stop_reason": resultat.stop_reason,
        "error": task.error,
    })


# vérifie si on peut encore faire une évaluation
def peut_evaluer(state: MissionState, llm: LLMClient) -> bool:
    if state.evaluations_done >= state.max_evaluations:
        return False
    if state.plan.compter(StepStatus.DONE) == 0:
        return False
    if trouver_budget_epuise(state, llm) is not None:
        return False
    return nombre_max_nouvelles_taches(state) > 0


# combien de nouvelles étapes on peut encore se permettre
def nombre_max_nouvelles_taches(state: MissionState) -> int:
    iterations_restantes = state.limits.max_iterations - state.iterations
    nombre_possible = iterations_restantes // MIN_ITERATIONS_PAR_ETAPE
    if nombre_possible > MAX_TACHES_PAR_EVALUATION:
        nombre_possible = MAX_TACHES_PAR_EVALUATION
    return nombre_possible


# demande à l'évaluateur s'il manque des choses
async def evaluer_progression(state: MissionState, deps: Dependances) -> int:
    changer_statut_mission(state, deps, MissionStatus.EVALUATING)

    recherches_restantes = None
    if deps.research is not None:
        recherches_restantes = state.budget.recherches_restantes

    appel_evaluator = evaluer_mission(
        state.plan, deps.llm, deps.research,
        max_nouvelles_taches=nombre_max_nouvelles_taches(state),
        iterations_restantes=state.limits.max_iterations - state.iterations,
        recherches_restantes=recherches_restantes,
    )
    try:
        verdict, usage = await asyncio.wait_for(
            appel_evaluator, timeout=secondes_restantes(state.calculer_heure_limite()))
    except TimeoutError:
        abandonner_evaluation(state, deps, "Évaluation impossible : temps maximal atteint.")
        return 0
    except LLMError as error:
        abandonner_evaluation(state, deps, f"Évaluation impossible : {error}")
        return 0

    state.evaluations_done += 1
    state.usage = state.usage.ajouter(usage)
    state.evaluation_gaps = verdict.gaps
    # on ajoute les étapes proposées au plan
    ajoutees = ajouter_taches(state.plan, verdict.new_tasks)

    resume_des_ajouts = []
    for tache in ajoutees:
        resume_des_ajouts.append({"id": tache.id, "description": tache.description,
                                  "depends_on": tache.depends_on})
    signaler(deps, EventType.EVALUATION_DONE, {
        "is_sufficient": verdict.is_sufficient,
        "coverage_score": verdict.coverage_score,
        "gaps": verdict.gaps,
        "new_tasks": resume_des_ajouts,
    })
    changer_statut_mission(state, deps, MissionStatus.RUNNING)
    return len(ajoutees)


# l'évaluation a raté, on continue sans elle
def abandonner_evaluation(state: MissionState, deps: Dependances, message: str) -> None:
    state.evaluations_done += 1
    signaler(deps, EventType.EVALUATION_DONE, {"error": message})
    changer_statut_mission(state, deps, MissionStatus.RUNNING)


# écrit la réponse finale à partir des étapes
async def produire_synthese(state: MissionState, deps: Dependances,
                            message_arret: str | None) -> MissionResult:
    # aucune étape réussie donc pas de synthèse
    if state.plan.compter(StepStatus.DONE) == 0:
        erreur = f"Aucune étape n'a pu être réalisée. {message_arret or ''}".strip()
        return await terminer_mission(state, deps, MissionStatus.FAILED, error=erreur)

    budget_epuise = trouver_budget_epuise(state, deps.llm, verifier_iterations=False)
    if budget_epuise:
        return await terminer_mission(state, deps, MissionStatus.FAILED,
                                      error=f"Synthèse impossible : {budget_epuise}")
    try:
        reponse, usage = await asyncio.wait_for(rediger_synthese(state.plan, deps.llm, deps.research,
                                                                 state.evaluation_gaps),
                                                timeout=secondes_restantes(state.calculer_heure_limite()))
    except TimeoutError:
        return await terminer_mission(state, deps, MissionStatus.FAILED,
                                      error="Temps maximal atteint pendant la synthèse.")
    except LLMError as error:
        return await terminer_mission(state, deps, MissionStatus.FAILED,
                                      error=f"Synthèse impossible : {error}")
    state.usage = state.usage.ajouter(usage)
    return await terminer_mission(state, deps, MissionStatus.COMPLETED, answer=reponse)


# sauve ce qui a été fait avant la coupure
async def gerer_interruption(state: MissionState, deps: Dependances) -> None:
    # on ajoute ce que l'étape coupée avait déjà fait
    if state.etape_en_cours is not None:
        state.iterations += state.etape_en_cours.iterations
        state.tool_calls += state.etape_en_cours.tool_calls
        state.usage = state.usage.ajouter(state.etape_en_cours.usage)
        state.etape_en_cours = None
    if state.plan:
        remettre_taches_en_attente(state.plan)
    if state.status not in STATUTS_TERMINAUX and state.status != MissionStatus.PAUSED:
        changer_statut_mission(state, deps, MissionStatus.PAUSED)
    await sauvegarder(state, deps)


# termine la mission, écrit le rapport et sauvegarde
async def terminer_mission(state: MissionState, deps: Dependances, status: MissionStatus,
                           answer: str | None = None, error: str | None = None) -> MissionResult:
    changer_statut_mission(state, deps, status)
    state.final_answer = answer
    state.error = error
    if answer:
        signaler(deps, EventType.FINAL_ANSWER, {"answer": answer})
    if error:
        signaler(deps, EventType.ERROR, {"error": error})
    state.cost_usd = deps.llm.estimer_cout(state.usage)
    produire_rapport(state, deps)
    await sauvegarder(state, deps)
    return construire_resultat(state, deps)


# écrit le rapport markdown si c'est possible
def produire_rapport(state: MissionState, deps: Dependances) -> None:
    if deps.reports_dir is None or state.plan is None:
        return
    sources, evidence = lire_sources_et_preuves(deps.research)
    donnees = preparer_donnees_rapport(state, sources, evidence)
    if not rapport_possible(donnees):
        return
    try:
        chemin = ecrire_rapport(construire_rapport(donnees), donnees, deps.reports_dir)
    except OSError as error:
        logger.exception("Écriture du rapport impossible")
        signaler(deps, EventType.ERROR, {"error": f"Rapport non écrit : {error}"})
        return
    state.report_path = str(chemin)
    signaler(deps, EventType.REPORT_WRITTEN, {"path": str(chemin)})


# rassemble toutes les infos pour le rapport
def preparer_donnees_rapport(state: MissionState, sources: list[SourceRecord],
                             evidence: list[EvidenceRecord]) -> DonneesRapport:
    return DonneesRapport(
        mission=state.mission, status=state.status, plan=state.plan, mission_id=state.mission_id,
        synthese=state.final_answer, error=state.error, sources=sources, evidence=evidence,
        evaluation_gaps=state.evaluation_gaps, evaluations_done=state.evaluations_done,
        iterations=state.iterations, tool_calls=state.tool_calls,
        searches_used=state.budget.searches_used, usage=state.usage, cost_usd=state.cost_usd,
        elapsed_seconds=state.secondes_ecoulees(),
    )


# change le statut de la mission et prévient les handlers
def changer_statut_mission(state: MissionState, deps: Dependances, nouveau_statut: MissionStatus) -> None:
    ancien_statut = state.status
    state.status = valider_transition(ancien_statut, nouveau_statut)
    signaler(deps, EventType.STATUS_CHANGED, {"from": ancien_statut, "to": nouveau_statut})


def signaler(deps: Dependances, event_type: EventType, payload: dict) -> None:
    emettre_evenement(deps.handlers, event_type, payload)


# on sauvegarde l'état en base si on a un store
async def sauvegarder(state: MissionState, deps: Dependances) -> None:
    state.cost_usd = deps.llm.estimer_cout(state.usage)
    if deps.store is not None:
        await deps.store.sauvegarder_etat(state, deps.research)


# récupère les sources et les preuves de la recherche
def lire_sources_et_preuves(research: ResearchSession | None) -> tuple[list[SourceRecord], list[EvidenceRecord]]:
    sources = []
    evidence = []
    if research is not None:
        for source in research.sources.values():
            sources.append(source)
        for preuve in research.evidence:
            evidence.append(preuve)
    return sources, evidence


# construit le résultat final de la mission
def construire_resultat(state: MissionState, deps: Dependances) -> MissionResult:
    sources, evidence = lire_sources_et_preuves(deps.research)
    return MissionResult(
        mission_id=state.mission_id, mission=state.mission, status=state.status, plan=state.plan,
        final_answer=state.final_answer, error=state.error, iterations=state.iterations,
        tool_calls=state.tool_calls, searches_used=state.budget.searches_used, usage=state.usage,
        cost_usd=deps.llm.estimer_cout(state.usage), report_path=state.report_path,
        sources=sources,
        evidence=evidence,
    )


# renvoie un message si un des budgets est épuisé
def trouver_budget_epuise(state: MissionState, llm: LLMClient, verifier_iterations: bool = True) -> str | None:
    limits = state.limits
    if verifier_iterations and state.iterations >= limits.max_iterations:
        return f"Budget d'itérations épuisé ({limits.max_iterations})."
    if state.usage.total_tokens >= limits.max_total_tokens:
        return f"Budget de tokens épuisé ({limits.max_total_tokens})."
    cout = llm.estimer_cout(state.usage)
    if limits.max_cost_usd is not None and cout is not None and cout >= limits.max_cost_usd:
        return f"Budget de coût épuisé ({limits.max_cost_usd}$)."
    if secondes_restantes(state.calculer_heure_limite()) <= 0:
        return f"Temps maximal atteint ({limits.timeout_seconds}s)."
    return None


# calcule les limites pour la prochaine étape
def calculer_limites_restantes(state: MissionState, llm: LLMClient) -> tuple[AgentLimits | None, str | None]:
    raison = trouver_budget_epuise(state, llm)
    if raison:
        return None, raison
    limits = state.limits
    cout = llm.estimer_cout(state.usage)
    cout_restant = None
    if limits.max_cost_usd is not None and cout is not None:
        cout_restant = limits.max_cost_usd - cout

    iterations_restantes = limits.max_iterations - state.iterations

    # on partage les tours restants entre les étapes
    etapes_restantes = 1
    if state.plan is not None:
        etapes_restantes = state.plan.compter(StepStatus.PENDING)
        if etapes_restantes < 1:
            etapes_restantes = 1

    part_equitable = iterations_restantes // etapes_restantes
    if part_equitable < MIN_ITERATIONS_PAR_ETAPE:
        part_equitable = MIN_ITERATIONS_PAR_ETAPE

    # on prend le plus petit des trois
    iterations_de_l_etape = min(state.max_iterations_per_task, part_equitable, iterations_restantes)

    return AgentLimits(
        max_iterations=iterations_de_l_etape,
        max_searches=limits.max_searches,
        max_total_tokens=limits.max_total_tokens - state.usage.total_tokens,
        max_cost_usd=cout_restant,
        timeout_seconds=secondes_restantes(state.calculer_heure_limite()),
    ), None


# demande au LLM d'écrire la réponse finale
async def rediger_synthese(plan: Plan, llm: LLMClient, research: ResearchSession | None = None,
                           lacunes: list[str] | None = None) -> tuple[str, TokenUsage]:
    response = await llm.chat([
        Message(role="system", content=SYNTHESIS_SYSTEM_PROMPT),
        Message(role="user", content=construire_consigne_synthese(plan, research, lacunes)),
    ])
    reponse = ""
    if response.content is not None:
        reponse = response.content.strip()
    if reponse == "":
        raise LLMResponseError("La synthèse est vide.")
    return reponse, response.usage
