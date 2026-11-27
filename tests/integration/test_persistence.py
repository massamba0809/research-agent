import asyncio
import json

import httpx
import pytest
from sqlalchemy import func, select

from research_agent.cli.main import _report
from research_agent.core.agent_loop import AgentLimits
from research_agent.core.exceptions import MissionNotFoundError, MissionNotResumableError
from research_agent.core.orchestrator import reprendre_mission, lancer_mission
from research_agent.core.state import FetchStatus, MissionStatus, StepStatus
from research_agent.llm.base import LLMResponse, TokenUsage, ToolCall
from research_agent.persistence.database import fermer_connexions, ouvrir_session
from research_agent.persistence.models import Artifact, Event, Task
from research_agent.persistence.repositories import (
    MissionStore,
    trouver_id_mission,
    lister_missions,
    charger_evenements,
)
from research_agent.research.engine import ResearchSession, creer_registre_recherche
from research_agent.tools.search.base import SearchResult

from fakes import FakeSearch, ScriptedLLM, answer, fake_resolver, html, web_client

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _close_engine():
    yield
    await fermer_connexions()


@pytest.fixture
async def cleanup():
    created = []
    yield created
    async with ouvrir_session() as db:
        for mission_id in created:
            task = await db.get(Task, mission_id)
            if task:
                await db.delete(task)
    await fermer_connexions()


def three_step_plan() -> LLMResponse:
    tasks = [{"id": f"t{i}", "description": f"Étape de recherche numéro {i}",
              "expected_result": f"Résultat {i}", "depends_on": []} for i in (1, 2, 3)]
    return answer(json.dumps({"tasks": tasks}))


def calls(*tool_calls) -> LLMResponse:
    return LLMResponse(tool_calls=[ToolCall(id=f"c{i}", name=n, arguments=a)
                                   for i, (n, a) in enumerate(tool_calls)],
                       usage=TokenUsage(input_tokens=10, output_tokens=10))


def new_research() -> ResearchSession:
    search = FakeSearch({"graphrag": [SearchResult(title="Article", url="https://site.test/a")]})
    return ResearchSession(search, web_client({"https://site.test/a": html()}), resolver=fake_resolver)


async def test_completed_mission_is_fully_saved(cleanup, tmp_path):
    research = new_research()
    store = MissionStore(artifacts_dir=tmp_path)
    llm = ScriptedLLM([
        three_step_plan(),
        calls(("web_search", {"query": "graphrag"}), ("web_fetch", {"url": "https://site.test/a"})),
        calls(("record_evidence", {"source_id": "S1", "claim": "GraphRAG construit un graphe",
                                   "quote": "GraphRAG construit un graphe de connaissances"})),
        answer("Résultat t1 [S1]"), answer("Résultat t2"), answer("Résultat t3"),
        answer("# Synthèse"),
    ])
    result = await lancer_mission("Mission persistée", llm, creer_registre_recherche(research),
                               AgentLimits(), max_evaluations=0, research=research, store=store)
    cleanup.append(result.mission_id)

    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(result.mission_id)
    assert saved.state.status == MissionStatus.COMPLETED
    assert saved.state.final_answer == "# Synthèse"
    assert [t.status for t in saved.state.plan.tasks] == [StepStatus.DONE] * 3
    assert saved.state.plan.trouver_tache("t1").result == "Résultat t1 [S1]"
    assert saved.state.iterations == 5 and saved.state.budget.searches_used == 1
    assert saved.state.usage == result.usage
    assert saved.sources[0].fetch_status == FetchStatus.OK
    assert saved.evidence[0].id == "E1" and saved.evidence[0].task_id == "t1"
    assert saved.page_texts["S1"] == research.page_texts["S1"]
    assert (tmp_path / str(result.mission_id) / "S1.txt").exists()

    events = await charger_evenements(result.mission_id, limit=500)
    types = [e.event_type for e in events]
    assert types[0] == "mission_started" and "plan_created" in types and "tool_call" in types
    assert any(e.step_id is not None for e in events)

    summaries = await lister_missions(limit=50)
    mine = next(s for s in summaries if s.id == result.mission_id)
    assert (mine.steps_done, mine.steps_total) == (3, 3)


async def test_interrupted_mission_can_be_resumed(cleanup, tmp_path):
    research = new_research()
    store = MissionStore(artifacts_dir=tmp_path)
    first_run = ScriptedLLM([
        three_step_plan(),
        calls(("web_search", {"query": "graphrag"}), ("web_fetch", {"url": "https://site.test/a"})),
        calls(("record_evidence", {"source_id": "S1", "claim": "GraphRAG construit un graphe",
                                   "quote": "GraphRAG construit un graphe de connaissances"})),
        answer("Résultat t1 [S1]"),
        asyncio.CancelledError(),
    ])
    with pytest.raises(asyncio.CancelledError):
        await lancer_mission("Mission interrompue", first_run, creer_registre_recherche(research),
                          AgentLimits(), max_evaluations=0, research=research, store=store)
    mission_id = store.mission_id
    cleanup.append(mission_id)

    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(mission_id)
    assert saved.state.status == MissionStatus.PAUSED
    statuses = {t.id: t.status for t in saved.state.plan.tasks}
    assert statuses == {"t1": StepStatus.DONE, "t2": StepStatus.PENDING, "t3": StepStatus.PENDING}
    assert len(saved.evidence) == 1 and saved.search_queries == {"graphrag": ["S1"]}

    resume_store = MissionStore(artifacts_dir=tmp_path)
    reloaded = await resume_store.charger_mission(mission_id)
    resumed_research = new_research()
    resumed_research.restaurer(reloaded.sources, reloaded.evidence, reloaded.page_texts,
                             reloaded.search_queries)
    second_run = ScriptedLLM([
        calls(("record_evidence", {"source_id": "S1", "claim": "Le RAG utilise des embeddings",
                                   "quote": "Le RAG classique recherche des passages similaires"})),
        answer("Résultat t2"), answer("Résultat t3"), answer("# Synthèse après reprise"),
    ])
    result = await reprendre_mission(reloaded.state, second_run, creer_registre_recherche(resumed_research),
                                  research=resumed_research, store=resume_store)

    assert result.status == MissionStatus.COMPLETED
    assert result.final_answer == "# Synthèse après reprise"
    assert len(second_run.calls) == 4
    assert "Étape de recherche numéro 2" in second_run.calls[0][0][1].content
    assert [e.id for e in result.evidence] == ["E1", "E2"]
    assert result.iterations == 3 + 1 + (1 + 1) + 1 and result.searches_used == 1

    final = await MissionStore(artifacts_dir=tmp_path).charger_mission(mission_id)
    assert final.state.status == MissionStatus.COMPLETED and len(final.evidence) == 2
    async with ouvrir_session() as db:
        artifacts = (await db.execute(select(func.count()).select_from(Artifact)
                                      .where(Artifact.task_id == mission_id))).scalar_one()
        paused_events = (await db.execute(select(func.count()).select_from(Event).where(
            Event.task_id == mission_id, Event.event_type == "status_changed",
            Event.payload["to"].astext == "PAUSED"))).scalar_one()
    assert artifacts == 1
    assert paused_events == 1


async def test_mission_killed_without_pause_is_resumable(cleanup, tmp_path):
    store = MissionStore(artifacts_dir=tmp_path)
    llm = ScriptedLLM([three_step_plan(), answer("Résultat t1"), answer("Résultat t2"),
                       answer("Résultat t3"), answer("Synthèse")])
    result = await lancer_mission("Mission tuée", llm, creer_registre_recherche(new_research()),
                               AgentLimits(), max_evaluations=0, store=store)
    cleanup.append(result.mission_id)
    async with ouvrir_session() as db:
        task = await db.get(Task, result.mission_id)
        task.status = "RUNNING"

    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(result.mission_id)
    resumed = await reprendre_mission(saved.state, ScriptedLLM([answer("Synthèse 2")]),
                                   creer_registre_recherche(new_research()))
    assert resumed.status == MissionStatus.COMPLETED


async def test_completed_mission_cannot_be_resumed(cleanup, tmp_path):
    store = MissionStore(artifacts_dir=tmp_path)
    llm = ScriptedLLM([three_step_plan(), answer("1"), answer("2"), answer("3"), answer("S")])
    result = await lancer_mission("Mission finie", llm, creer_registre_recherche(new_research()),
                               AgentLimits(), max_evaluations=0, store=store)
    cleanup.append(result.mission_id)
    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(result.mission_id)
    with pytest.raises(MissionNotResumableError):
        await reprendre_mission(saved.state, ScriptedLLM([]), creer_registre_recherche(new_research()))


async def test_find_mission_by_prefix(cleanup, tmp_path):
    store = MissionStore(artifacts_dir=tmp_path)
    result = await lancer_mission("Mission préfixe", ScriptedLLM([LLMResponse(content="")] * 3),
                               creer_registre_recherche(new_research()), AgentLimits(), max_evaluations=0, store=store)
    cleanup.append(result.mission_id)
    assert await trouver_id_mission(str(result.mission_id)[:8]) == result.mission_id
    with pytest.raises(MissionNotFoundError):
        await trouver_id_mission("%%%%")
    with pytest.raises(MissionNotFoundError):
        await trouver_id_mission("ffffffff-ffff")


async def test_modified_artifact_is_detected(cleanup, tmp_path):
    research = new_research()
    store = MissionStore(artifacts_dir=tmp_path)
    llm = ScriptedLLM([
        three_step_plan(),
        calls(("web_fetch", {"url": "https://site.test/a"})),
        answer("1"), answer("2"), answer("3"), answer("S"),
    ])
    result = await lancer_mission("Mission artefact", llm, creer_registre_recherche(research),
                               AgentLimits(), max_evaluations=0, research=research, store=store)
    cleanup.append(result.mission_id)
    (tmp_path / str(result.mission_id) / "S1.txt").write_text("contenu falsifié")

    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(result.mission_id)
    assert saved.missing_artifacts == ["S1"] and "S1" not in saved.page_texts


def one_step_plan() -> LLMResponse:
    return answer(json.dumps({"tasks": [{"id": "t1", "description": "Étape de recherche numéro 1",
                                         "expected_result": "Résultat 1", "depends_on": []}]}))


def verdict_with_new_task() -> LLMResponse:
    return answer(json.dumps({
        "is_sufficient": False, "coverage_score": 4, "gaps": ["Il manque les chiffres récents"],
        "new_tasks": [{"description": "Chercher les chiffres récents", "expected_result": "Des chiffres",
                       "depends_on": ["t1"]}],
    }))


async def test_task_added_by_evaluator_is_saved(cleanup, tmp_path):
    store = MissionStore(artifacts_dir=tmp_path)
    llm = ScriptedLLM([one_step_plan(), answer("Résultat t1"), verdict_with_new_task(),
                       answer("Résultat t2"), answer("# Synthèse")])
    result = await lancer_mission("Mission évaluée", llm, creer_registre_recherche(new_research()),
                                  AgentLimits(), max_evaluations=1, store=store)
    cleanup.append(result.mission_id)

    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(result.mission_id)
    t2 = saved.state.plan.trouver_tache("t2")
    assert t2.added_by_evaluation and t2.status == StepStatus.DONE and t2.depends_on == ["t1"]
    assert saved.state.plan.trouver_tache("t1").added_by_evaluation is False
    assert saved.state.evaluations_done == 1 and saved.state.max_evaluations == 1
    assert saved.state.evaluation_gaps == ["Il manque les chiffres récents"]
    types = [e.event_type for e in await charger_evenements(result.mission_id, limit=100)]
    assert "evaluation_done" in types


async def test_resume_after_interruption_of_added_task_does_not_reevaluate(cleanup, tmp_path):
    store = MissionStore(artifacts_dir=tmp_path)
    first_run = ScriptedLLM([one_step_plan(), answer("Résultat t1"), verdict_with_new_task(),
                             asyncio.CancelledError()])
    with pytest.raises(asyncio.CancelledError):
        await lancer_mission("Mission évaluée interrompue", first_run,
                             creer_registre_recherche(new_research()), AgentLimits(),
                             max_evaluations=1, store=store)
    cleanup.append(store.mission_id)

    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(store.mission_id)
    assert saved.state.status == MissionStatus.PAUSED
    assert saved.state.plan.trouver_tache("t2").status == StepStatus.PENDING

    resumed = await reprendre_mission(saved.state, ScriptedLLM([answer("Résultat t2"), answer("# S")]),
                                      creer_registre_recherche(new_research()))
    assert resumed.status == MissionStatus.COMPLETED and resumed.final_answer == "# S"


async def test_report_path_is_saved_and_report_command_regenerates_it(cleanup, tmp_path, monkeypatch):
    research = new_research()
    store = MissionStore(artifacts_dir=tmp_path)
    llm = ScriptedLLM([
        one_step_plan(),
        calls(("web_search", {"query": "graphrag"}), ("web_fetch", {"url": "https://site.test/a"})),
        calls(("record_evidence", {"source_id": "S1", "claim": "GraphRAG construit un graphe",
                                   "quote": "GraphRAG construit un graphe de connaissances"})),
        answer("Résultat t1 [S1]"), answer("# Synthèse [S1]"),
    ])
    result = await lancer_mission("Mission rapport", llm, creer_registre_recherche(research),
                                  AgentLimits(), max_evaluations=0, research=research, store=store,
                                  reports_dir=tmp_path / "reports")
    cleanup.append(result.mission_id)
    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(result.mission_id)
    assert saved.report_path == result.report_path and saved.state.report_path == result.report_path

    monkeypatch.chdir(tmp_path)
    chemin, markdown = await _report(str(result.mission_id)[:8])
    assert "### Synthèse [S1]" in markdown and " ?]" not in markdown
    assert "https://site.test/a" in markdown and "GraphRAG construit un graphe" in markdown
    saved = await MissionStore(artifacts_dir=tmp_path).charger_mission(result.mission_id)
    assert saved.report_path == str(chemin)
