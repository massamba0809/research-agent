import asyncio
import logging

from research_agent.cli.display import formater_evenement
from research_agent.core.events import AgentEvent, EventType

logger = logging.getLogger(__name__)


# une mission lancée depuis l'interface web et ses événements
class MissionEnCours:
    def __init__(self, mission_id: str | None = None) -> None:
        self.mission_id = mission_id
        self.evenements: list[dict] = []
        self.tache: asyncio.Task | None = None
        self.id_connu = asyncio.Event()
        if mission_id is not None:
            self.id_connu.set()

    # handler appelé par l'agent à chaque événement
    def recevoir_evenement(self, event: AgentEvent) -> None:
        if event.type == EventType.MISSION_STARTED and event.payload.get("mission_id"):
            self.mission_id = event.payload["mission_id"]
            self.id_connu.set()
        ajouter_evenement(self.evenements, event)

    def est_en_cours(self) -> bool:
        if self.tache is None:
            return False
        return not self.tache.done()


# on garde l'événement sous forme de texte lisible
def ajouter_evenement(liste: list[dict], event: AgentEvent) -> None:
    try:
        texte = formater_evenement(event)
    except Exception:
        logger.exception("Événement impossible à afficher")
        return
    if texte is None:
        return
    liste.append({"type": event.type, "texte": texte, "date": event.created_at.isoformat()})


# les missions lancées depuis le serveur, rangées par id
MISSIONS_EN_COURS: dict[str, MissionEnCours] = {}


def trouver_mission_en_cours(mission_id: str) -> MissionEnCours | None:
    return MISSIONS_EN_COURS.get(mission_id)


# vrai si la mission tourne en ce moment sur le serveur
def mission_tourne(mission_id: str) -> bool:
    suivi = trouver_mission_en_cours(mission_id)
    if suivi is None:
        return False
    return suivi.est_en_cours()


# on attend que l'agent ait créé la mission en base
async def attendre_id_mission(suivi: MissionEnCours, secondes: float = 30) -> str:
    attente = asyncio.create_task(suivi.id_connu.wait())
    await asyncio.wait([attente, suivi.tache], timeout=secondes, return_when=asyncio.FIRST_COMPLETED)
    attente.cancel()
    if suivi.id_connu.is_set():
        return suivi.mission_id
    # la mission a planté avant de démarrer : on renvoie son erreur
    if suivi.tache.done():
        suivi.tache.result()
    raise TimeoutError("La mission n'a pas démarré à temps.")


# arrête toutes les missions quand le serveur s'arrête
async def arreter_toutes_les_missions() -> None:
    taches = []
    for suivi in MISSIONS_EN_COURS.values():
        if suivi.est_en_cours():
            suivi.tache.cancel()
            taches.append(suivi.tache)
    if taches:
        await asyncio.gather(*taches, return_exceptions=True)
