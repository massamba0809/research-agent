import asyncio
import uuid
from datetime import UTC, datetime

import pytest
from fastapi.testclient import TestClient

from research_agent.api import main as api
from research_agent.api.missions_en_cours import MissionEnCours, attendre_id_mission
from research_agent.core.events import AgentEvent, EventType
from research_agent.core.exceptions import LLMConfigurationError, MissionNotFoundError
from research_agent.persistence.repositories import MissionSummary


def test_liste_des_missions_en_json(monkeypatch):
    mission_id = uuid.uuid4()

    async def fausse_liste(limite):
        return [MissionSummary(id=mission_id, objective="Question test", status="COMPLETED",
                               created_at=datetime(2026, 11, 27, tzinfo=UTC), steps_done=2,
                               steps_total=3, cost_usd=0.01)]

    monkeypatch.setattr(api, "lister_missions", fausse_liste)
    with TestClient(api.app) as client:
        reponse = client.get("/api/missions")
    assert reponse.status_code == 200
    mission = reponse.json()[0]
    assert mission["id"] == str(mission_id)
    assert mission["etapes_terminees"] == 2
    assert mission["en_cours"] is False


def test_mission_introuvable_donne_404(monkeypatch):
    async def introuvable(prefix):
        raise MissionNotFoundError("Aucune mission ne commence par 'abcd'.")

    monkeypatch.setattr(api, "trouver_id_mission", introuvable)
    with TestClient(api.app) as client:
        reponse = client.get("/api/missions/abcd")
    assert reponse.status_code == 404
    assert "abcd" in reponse.json()["detail"]


def test_mission_trop_courte_refusee():
    with TestClient(api.app) as client:
        reponse = client.post("/api/missions", json={"mission": "a"})
    assert reponse.status_code == 422


def test_erreur_de_config_donne_400(monkeypatch):
    async def base_ok():
        return "PostgreSQL 15"

    def sans_cle(settings):
        raise LLMConfigurationError("Clé API manquante : définissez DEEPSEEK_API_KEY dans .env.")

    monkeypatch.setattr(api, "verifier_connexion", base_ok)
    monkeypatch.setattr(api, "creer_dependances", sans_cle)
    with TestClient(api.app) as client:
        reponse = client.post("/api/missions", json={"mission": "Une vraie question"})
    assert reponse.status_code == 400
    assert "DEEPSEEK_API_KEY" in reponse.json()["detail"]


def test_le_suivi_retient_id_et_texte_des_evenements():
    suivi = MissionEnCours()
    suivi.recevoir_evenement(AgentEvent(type=EventType.MISSION_STARTED,
                                        payload={"mission_id": "1234abcd-0000", "resumed": False}))
    suivi.recevoir_evenement(AgentEvent(type=EventType.FINAL_ANSWER, payload={"answer": "ok"}))
    assert suivi.mission_id == "1234abcd-0000"
    assert suivi.id_connu.is_set()
    assert len(suivi.evenements) == 1
    assert suivi.evenements[0]["texte"] == "Mission 1234abcd démarrée"


async def test_attendre_id_renvoie_erreur_si_la_mission_plante():
    suivi = MissionEnCours()

    async def plante():
        raise LLMConfigurationError("clé refusée")

    suivi.tache = asyncio.create_task(plante())
    with pytest.raises(LLMConfigurationError):
        await attendre_id_mission(suivi, secondes=2)


async def test_attendre_id_renvoie_id_des_que_connu():
    suivi = MissionEnCours()

    async def demarre():
        suivi.recevoir_evenement(AgentEvent(type=EventType.MISSION_STARTED,
                                            payload={"mission_id": "abcd", "resumed": False}))
        await asyncio.sleep(10)

    suivi.tache = asyncio.create_task(demarre())
    assert await attendre_id_mission(suivi, secondes=2) == "abcd"
    suivi.tache.cancel()
