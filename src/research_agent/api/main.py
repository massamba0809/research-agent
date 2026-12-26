import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from research_agent.api.missions_en_cours import (
    MISSIONS_EN_COURS,
    MissionEnCours,
    ajouter_evenement,
    arreter_toutes_les_missions,
    attendre_id_mission,
    mission_tourne,
    trouver_mission_en_cours,
)
from research_agent.config import lire_config
from research_agent.core.agent_loop import AgentLimits
from research_agent.core.events import AgentEvent, EventType
from research_agent.core.exceptions import MissionNotFoundError, ResearchAgentError
from research_agent.core.orchestrator import lancer_mission, preparer_donnees_rapport, reprendre_mission
from research_agent.core.state import STATUTS_TERMINAUX
from research_agent.dependances import creer_dependances, fermer_dependances
from research_agent.persistence.database import fermer_connexions, verifier_connexion
from research_agent.persistence.repositories import (
    MissionStore,
    SavedMission,
    charger_evenements,
    lister_missions,
    trouver_id_mission,
)
from research_agent.reporting.report_generator import REPORTS_DIR, construire_rapport, rapport_possible
from research_agent.research.engine import creer_registre_recherche

logger = logging.getLogger(__name__)
LOG_FILE = Path("logs/agent.log")
DOSSIER_INTERFACE = Path("frontend/dist")


# réglages des logs au démarrage, arrêt propre à la fin
@asynccontextmanager
async def cycle_de_vie(app: FastAPI):
    LOG_FILE.parent.mkdir(exist_ok=True)
    logging.basicConfig(filename=LOG_FILE, level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s : %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    yield
    # les missions en cours passent en pause avant l'arrêt
    await arreter_toutes_les_missions()
    await fermer_connexions()


app = FastAPI(title="Autonomous Research Agent", lifespan=cycle_de_vie)


# une mission introuvable donne une erreur 404
@app.exception_handler(MissionNotFoundError)
async def erreur_mission_introuvable(request: Request, error: MissionNotFoundError):
    return JSONResponse(status_code=404, content={"detail": str(error)})


# les autres erreurs de l'agent donnent une erreur 400
@app.exception_handler(ResearchAgentError)
async def erreur_agent(request: Request, error: ResearchAgentError):
    return JSONResponse(status_code=400, content={"detail": str(error)})


# ce que l'interface envoie pour lancer une mission
class NouvelleMission(BaseModel):
    mission: str = Field(min_length=3, max_length=2000)


@app.get("/api/missions")
async def liste_des_missions(limite: int = 50) -> list[dict]:
    missions = await lister_missions(limite)
    resultat = []
    for mission in missions:
        resultat.append({
            "id": str(mission.id),
            "objectif": mission.objective,
            "statut": mission.status,
            "cree_le": mission.created_at.isoformat(),
            "etapes_terminees": mission.steps_done,
            "etapes_total": mission.steps_total,
            "cout_usd": mission.cost_usd,
            "en_cours": mission_tourne(str(mission.id)),
        })
    return resultat


@app.post("/api/missions")
async def nouvelle_mission(demande: NouvelleMission) -> dict:
    settings = lire_config()
    await verifier_connexion()
    llm, http_client, research = creer_dependances(settings)
    limits = AgentLimits.depuis_config(settings)
    suivi = MissionEnCours()

    # la mission tourne en arrière-plan pendant qu'on répond à l'interface
    async def executer() -> None:
        try:
            await lancer_mission(demande.mission, llm, creer_registre_recherche(research), limits,
                                 max_iterations_per_task=settings.max_iterations_per_task,
                                 max_evaluations=settings.max_evaluations,
                                 handlers=[suivi.recevoir_evenement], research=research,
                                 store=MissionStore(), reports_dir=REPORTS_DIR)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.exception("La mission a planté")
            signaler_erreur(suivi, error)
            raise
        finally:
            await fermer_dependances(llm, http_client)

    suivi.tache = asyncio.create_task(executer())
    mission_id = await attendre_id_mission(suivi)
    MISSIONS_EN_COURS[mission_id] = suivi
    return {"id": mission_id}


@app.get("/api/missions/{mission_id}")
async def detail_mission(mission_id: str) -> dict:
    saved = await charger_mission(mission_id)
    return mission_en_json(saved)


@app.get("/api/missions/{mission_id}/evenements")
async def evenements_mission(mission_id: str) -> dict:
    uuid_mission = await trouver_id_mission(mission_id)
    suivi = trouver_mission_en_cours(str(uuid_mission))
    if suivi is not None:
        return {"evenements": suivi.evenements, "en_cours": suivi.est_en_cours()}

    # mission lancée avant le démarrage du serveur : on lit la base
    lignes = await charger_evenements(uuid_mission, 300)
    evenements = []
    for ligne in lignes:
        # un événement lié à une étape est affiché en retrait
        etape = None
        if ligne.step_id is not None:
            etape = str(ligne.step_id)
        try:
            event = AgentEvent(type=EventType(ligne.event_type), payload=ligne.payload,
                               task_id=etape, created_at=ligne.created_at)
        except ValueError:
            continue
        ajouter_evenement(evenements, event)
    return {"evenements": evenements, "en_cours": False}


@app.get("/api/missions/{mission_id}/rapport")
async def rapport_mission(mission_id: str) -> dict:
    saved = await charger_mission(mission_id)
    if saved.state.plan is None:
        raise MissionNotFoundError("Pas encore de rapport : la mission n'a pas de plan.")
    donnees = preparer_donnees_rapport(saved.state, saved.sources, saved.evidence)
    if not rapport_possible(donnees):
        raise MissionNotFoundError("Pas encore de rapport : aucune étape terminée.")
    return {"markdown": construire_rapport(donnees)}


@app.post("/api/missions/{mission_id}/arreter")
async def arreter_mission(mission_id: str) -> dict:
    vrai_id = str(await trouver_id_mission(mission_id))
    suivi = trouver_mission_en_cours(vrai_id)
    if suivi is None or not suivi.est_en_cours():
        raise ResearchAgentError("Cette mission ne tourne pas en ce moment.")
    # l'agent met la mission en pause et la sauvegarde
    suivi.tache.cancel()
    await asyncio.gather(suivi.tache, return_exceptions=True)
    return {"id": vrai_id}


@app.post("/api/missions/{mission_id}/reprendre")
async def reprendre(mission_id: str) -> dict:
    uuid_mission = await trouver_id_mission(mission_id)
    vrai_id = str(uuid_mission)
    if mission_tourne(vrai_id):
        raise ResearchAgentError("Cette mission tourne déjà.")
    # le store qui charge la mission la connaît ensuite pour la sauvegarder
    store = MissionStore()
    saved = await store.charger_mission(uuid_mission)
    settings = lire_config()
    llm, http_client, research = creer_dependances(settings)
    research.restaurer(saved.sources, saved.evidence, saved.page_texts, saved.search_queries)
    suivi = MissionEnCours(vrai_id)

    async def executer() -> None:
        try:
            await reprendre_mission(saved.state, llm, creer_registre_recherche(research),
                                    handlers=[suivi.recevoir_evenement], research=research,
                                    store=store, reports_dir=REPORTS_DIR)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            logger.exception("La reprise a planté")
            signaler_erreur(suivi, error)
            raise
        finally:
            await fermer_dependances(llm, http_client)

    suivi.tache = asyncio.create_task(executer())
    MISSIONS_EN_COURS[vrai_id] = suivi
    return {"id": vrai_id}


# on ajoute l'erreur au journal pour que l'interface l'affiche
def signaler_erreur(suivi: MissionEnCours, error: Exception) -> None:
    suivi.evenements.append({"type": "error", "texte": f"Erreur : {error}", "date": None})


async def charger_mission(mission_id: str) -> SavedMission:
    vrai_id = await trouver_id_mission(mission_id)
    return await MissionStore().charger_mission(vrai_id)


# transforme une mission sauvegardée en dictionnaire pour l'interface
def mission_en_json(saved: SavedMission) -> dict:
    state = saved.state
    plan = None
    if state.plan is not None:
        plan = state.plan.model_dump(mode="json")
    sources = []
    for source in saved.sources:
        sources.append(source.model_dump(mode="json"))
    preuves = []
    for preuve in saved.evidence:
        preuves.append(preuve.model_dump(mode="json"))
    cree_le = None
    if saved.created_at is not None:
        cree_le = saved.created_at.isoformat()
    return {
        "id": str(state.mission_id),
        "objectif": state.mission,
        "statut": state.status,
        "terminee": state.status in STATUTS_TERMINAUX,
        "en_cours": mission_tourne(str(state.mission_id)),
        "plan": plan,
        "reponse_finale": state.final_answer,
        "erreur": state.error,
        "iterations": state.iterations,
        "recherches": state.budget.searches_used,
        "tokens": state.usage.total_tokens,
        "cout_usd": state.cost_usd,
        "sources": sources,
        "preuves": preuves,
        "cree_le": cree_le,
    }


# si l'interface a été construite, le serveur l'affiche aussi
if DOSSIER_INTERFACE.exists():
    app.mount("/", StaticFiles(directory=DOSSIER_INTERFACE, html=True), name="interface")
