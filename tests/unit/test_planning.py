import json

import pytest
from pydantic import ValidationError

from research_agent.core.agent_loop import AgentLimits
from research_agent.core.events import EventType
from research_agent.core.exceptions import LLMRequestError
from research_agent.core.state import MissionStatus, StepStatus
from research_agent.memory.context_manager import construire_consigne_etape
from research_agent.planning.plan import (
    Plan,
    PlanDraft,
    terminer_tache,
    marquer_tache_echouee,
    prochaine_tache,
    demarrer_tache,
)
from research_agent.planning.planner import creer_plan
from research_agent.core.orchestrator import lancer_mission
from research_agent.tools.registry import creer_registre_par_defaut

from fakes import ScriptedLLM, answer, tool_request


def task(task_id: str, depends_on=()):
    return {"id": task_id, "description": f"Description de l'étape {task_id}",
            "expected_result": f"Résultat {task_id}", "depends_on": list(depends_on)}


def plan_from(*tasks) -> Plan:
    return Plan.depuis_brouillon("Mission de test", PlanDraft(tasks=list(tasks)))


def plan_response(*tasks):
    return answer(json.dumps({"tasks": list(tasks)}))


@pytest.mark.parametrize("tasks, message", [
    ([task("t1"), task("t1")], "double"),
    ([task("t1", ["t9"])], "inexistantes"),
    ([task("t1", ["t1"])], "elle-même"),
    ([task("t1", ["t3"]), task("t2", ["t1"]), task("t3", ["t2"])], "circulaires"),
    ([], "at least 1"),
    ([task(f"t{i}") for i in range(1, 10)], "at most 8"),
])
def test_invalid_plans_are_rejected(tasks, message):
    with pytest.raises(ValidationError, match=message):
        PlanDraft(tasks=tasks)


def test_invalid_task_id_is_rejected():
    with pytest.raises(ValidationError):
        PlanDraft(tasks=[task("etape-1")])


def test_next_task_respects_dependencies_even_if_listed_out_of_order():
    plan = plan_from(task("t1", ["t2"]), task("t2"))
    first = prochaine_tache(plan)
    assert first.id == "t2"
    demarrer_tache(first)
    terminer_tache(first, "fait")
    assert prochaine_tache(plan).id == "t1"


def test_failed_dependency_skips_the_whole_chain():
    plan = plan_from(task("t1"), task("t2", ["t1"]), task("t3", ["t2"]), task("t4"))
    t1 = prochaine_tache(plan)
    demarrer_tache(t1)
    marquer_tache_echouee(t1, "erreur")

    assert prochaine_tache(plan).id == "t4"
    assert plan.trouver_tache("t2").status == StepStatus.SKIPPED
    assert plan.trouver_tache("t3").status == StepStatus.SKIPPED
    assert "t2" in plan.trouver_tache("t3").error


def test_task_status_changes_are_controlled():
    plan = plan_from(task("t1"))
    with pytest.raises(ValueError):
        terminer_tache(plan.trouver_tache("t1"), "pas démarrée")


def test_task_context_contains_only_dependency_results():
    plan = plan_from(task("t1"), task("t2"), task("t3", ["t1"]))
    for t in plan.tasks[:2]:
        demarrer_tache(t)
        terminer_tache(t, f"RÉSULTAT-{t.id}")
    instruction = construire_consigne_etape(plan, plan.trouver_tache("t3"))
    assert "Mission de test" in instruction
    assert "RÉSULTAT-t1" in instruction
    assert "RÉSULTAT-t2" not in instruction


async def test_planner_builds_plan_from_llm_json():
    llm = ScriptedLLM([plan_response(task("t1"), task("t2", ["t1"]))])
    plan, usage = await creer_plan("Comparer RAG et GraphRAG", llm)
    assert [t.id for t in plan.tasks] == ["t1", "t2"]
    assert all(t.status == StepStatus.PENDING for t in plan.tasks)
    assert usage.total_tokens > 0


async def test_planner_asks_llm_to_fix_a_cyclic_plan():
    llm = ScriptedLLM([
        plan_response(task("t1", ["t2"]), task("t2", ["t1"])),
        plan_response(task("t1"), task("t2", ["t1"])),
    ])
    plan, _ = await creer_plan("Mission", llm)
    assert plan.trouver_tache("t2").depends_on == ["t1"]
    correction_request = llm.calls[1][0][-1].content
    assert "circulaires" in correction_request


async def mission(llm, limits=None, events=None, per_task=8, evaluations=0):
    return await lancer_mission("Mission de test", llm, creer_registre_par_defaut(),
                             limits or AgentLimits(), max_iterations_per_task=per_task,
                             max_evaluations=evaluations,
                             handlers=[events.append] if events is not None else None)


async def test_full_mission_plan_tasks_and_synthesis():
    llm = ScriptedLLM([
        plan_response(task("t1"), task("t2", ["t1"])),
        answer("Résultat de t1"),
        tool_request("40 + 2"), answer("Résultat de t2 : 42"),
        answer("# Synthèse finale"),
    ])
    events = []
    result = await mission(llm, events=events)

    assert result.status == MissionStatus.COMPLETED
    assert result.final_answer == "# Synthèse finale"
    assert [t.status for t in result.plan.tasks] == [StepStatus.DONE, StepStatus.DONE]
    assert result.iterations == 3 and result.tool_calls == 1
    t2_instruction = llm.calls[2][0][1].content
    assert "Résultat de t1" in t2_instruction
    assert "Résultat de t2 : 42" in llm.calls[-1][0][1].content

    mission_statuses = [(e.payload["from"], e.payload["to"]) for e in events
                        if e.type == EventType.STATUS_CHANGED and e.task_id is None]
    assert mission_statuses == [("PENDING", "PLANNING"), ("PLANNING", "RUNNING"),
                                ("RUNNING", "COMPLETED")]
    assert all(e.task_id == "t2" for e in events if e.type == EventType.TOOL_CALL)


async def test_planning_failure_fails_the_mission():
    result = await mission(ScriptedLLM([LLMRequestError("API en panne")]))
    assert result.status == MissionStatus.FAILED
    assert "Planification impossible" in result.error
    assert result.plan is None


async def test_failed_task_skips_dependents_but_mission_still_synthesizes():
    llm = ScriptedLLM([
        plan_response(task("t1"), task("t2", ["t1"]), task("t3")),
        LLMRequestError("erreur sur t1"),
        answer("Résultat de t3"),
        answer("Synthèse partielle"),
    ])
    result = await mission(llm)
    statuses = {t.id: t.status for t in result.plan.tasks}
    assert statuses == {"t1": StepStatus.FAILED, "t2": StepStatus.SKIPPED, "t3": StepStatus.DONE}
    assert result.status == MissionStatus.COMPLETED
    assert "non réalisée" in llm.calls[-1][0][1].content


async def test_global_iteration_budget_is_shared_across_tasks():
    def stubborn(tools):
        return tool_request("1 + 1") if tools else answer("Réponse forcée")

    llm = ScriptedLLM([plan_response(task("t1"), task("t2"), task("t3"))] + [stubborn] * 20)
    result = await mission(llm, limits=AgentLimits(max_iterations=4), per_task=3)

    statuses = [t.status for t in result.plan.tasks]
    assert statuses == [StepStatus.DONE, StepStatus.DONE, StepStatus.SKIPPED]
    assert result.iterations == 4
    assert result.status == MissionStatus.COMPLETED
    assert "non réalisée" in llm.calls[-1][0][1].content


async def test_synthesis_is_refused_when_token_budget_is_exhausted():
    llm = ScriptedLLM([plan_response(task("t1")), answer("Résultat", tokens=500), answer("jamais")])
    result = await mission(llm, limits=AgentLimits(max_total_tokens=100))
    assert result.status == MissionStatus.FAILED
    assert "tokens" in result.error


async def test_no_task_done_fails_the_mission():
    llm = ScriptedLLM([plan_response(task("t1")), LLMRequestError("panne")])
    result = await mission(llm)
    assert result.status == MissionStatus.FAILED
    assert "Aucune étape" in result.error


async def test_iteration_budget_is_shared_fairly_between_tasks():
    def stubborn(tools):
        return tool_request("1 + 1") if tools else answer("Réponse forcée")

    llm = ScriptedLLM([plan_response(task("t1"), task("t2"), task("t3"))] + [stubborn] * 30)
    events = []
    result = await mission(llm, limits=AgentLimits(max_iterations=9), events=events, per_task=8)

    assert [t.status for t in result.plan.tasks] == [StepStatus.DONE] * 3
    iterations_per_task = {}
    for event in events:
        if event.type == EventType.ITERATION_STARTED:
            iterations_per_task[event.task_id] = event.payload["max_iterations"]
    assert iterations_per_task == {"t1": 3, "t2": 3, "t3": 3}
    assert result.status == MissionStatus.COMPLETED


def test_task_instruction_announces_budget():
    plan = plan_from(task("t1"))
    instruction = construire_consigne_etape(plan, plan.trouver_tache("t1"), iterations_budget=3, searches_left=7)
    assert "3 itérations" in instruction and "PLUSIEURS appels" in instruction
    assert "Recherches web restantes pour TOUTE la mission : 7" in instruction


class RecordingStore:
    def __init__(self):
        self.mission_id = None
        self.checkpoints = []

    async def creer_mission(self, state):
        return None

    def enregistrer_evenement(self, event):
        pass

    async def sauvegarder_etat(self, state, research):
        self.checkpoints.append((state.status, state.iterations, state.tool_calls,
                                 state.usage.total_tokens, [t.status for t in state.plan.tasks]
                                 if state.plan else None))


async def test_interrupted_task_consumption_is_kept_in_budget():
    import asyncio

    llm = ScriptedLLM([
        plan_response(task("t1")),
        tool_request("1+1", tokens=50),
        asyncio.CancelledError(),
    ])
    store = RecordingStore()
    with pytest.raises(asyncio.CancelledError):
        await lancer_mission("Mission", llm, creer_registre_par_defaut(), AgentLimits(), store=store)

    status, iterations, tool_calls, tokens, steps = store.checkpoints[-1]
    assert status == MissionStatus.PAUSED
    assert steps == [StepStatus.PENDING]
    assert (iterations, tool_calls) == (2, 1)
    assert tokens == 20 + 100
