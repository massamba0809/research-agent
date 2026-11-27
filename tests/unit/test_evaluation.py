import json

from research_agent.core.agent_loop import AgentLimits, lancer_boucle_agent
from research_agent.core.events import EventType
from research_agent.core.state import MissionStatus, StepStatus
from research_agent.core.orchestrator import lancer_mission
from research_agent.llm.base import LLMResponse, Message, TokenUsage, ToolCall
from research_agent.memory.context_manager import (
    MARQUEUR_COMPACTE,
    compacter_anciens_resultats,
    construire_consigne_evaluation,
)
from research_agent.planning.plan import Plan, PlanDraft, ajouter_taches, demarrer_tache, terminer_tache
from research_agent.planning.task import ProposedTask
from research_agent.tools.base import Tool, ToolArguments
from research_agent.tools.registry import creer_registre_par_defaut

from fakes import ScriptedLLM, answer, tool_request


def task(task_id: str, depends_on=()):
    return {"id": task_id, "description": f"Description de l'étape {task_id}",
            "expected_result": f"Résultat {task_id}", "depends_on": list(depends_on)}


def plan_response(*tasks):
    return answer(json.dumps({"tasks": list(tasks)}))


def nouvelle_tache(description: str, depends_on=()):
    return {"description": description, "expected_result": "Un résultat précis",
            "depends_on": list(depends_on)}


def verdict(is_sufficient: bool, gaps=(), new_tasks=(), score=5):
    return answer(json.dumps({"is_sufficient": is_sufficient, "coverage_score": score,
                              "gaps": list(gaps), "new_tasks": list(new_tasks)}))


async def mission(llm, limits=None, events=None, evaluations=1):
    return await lancer_mission("Mission de test", llm, creer_registre_par_defaut(),
                                limits or AgentLimits(), max_evaluations=evaluations,
                                handlers=[events.append] if events is not None else None)


def statuts_mission(events):
    return [e.payload["to"] for e in events if e.type == EventType.STATUS_CHANGED and e.task_id is None]


def test_added_tasks_get_ids_chosen_by_the_program():
    plan = Plan.depuis_brouillon("Mission", PlanDraft(tasks=[task("t1"), task("t5")]))
    demarrer_tache(plan.trouver_tache("t1"))
    terminer_tache(plan.trouver_tache("t1"), "fait")

    ajoutees = ajouter_taches(plan, [
        ProposedTask(**nouvelle_tache("Chercher les chiffres manquants", ["t1", "t5", "t42"])),
        ProposedTask(**nouvelle_tache("Vérifier la date de publication")),
    ])

    assert [t.id for t in ajoutees] == ["t6", "t7"]
    assert ajoutees[0].depends_on == ["t1"]
    assert all(t.added_by_evaluation for t in ajoutees)
    assert all(t.status == StepStatus.PENDING for t in ajoutees)


async def test_evaluator_adds_a_task_which_is_executed_before_synthesis():
    llm = ScriptedLLM([
        plan_response(task("t1"), task("t2")),
        answer("Résultat de t1"),
        answer("Résultat de t2"),
        verdict(False, gaps=["Les chiffres de 2025 manquent"],
                new_tasks=[nouvelle_tache("Trouver les chiffres de 2025", ["t1"])]),
        answer("Résultat de t3 : chiffres trouvés"),
        answer("# Synthèse"),
    ])
    events = []
    result = await mission(llm, events=events)

    assert result.status == MissionStatus.COMPLETED
    assert [t.id for t in result.plan.tasks] == ["t1", "t2", "t3"]
    t3 = result.plan.trouver_tache("t3")
    assert t3.status == StepStatus.DONE and t3.added_by_evaluation
    assert "Résultat de t1" in llm.calls[4][0][1].content
    synthese = llm.calls[-1][0][1].content
    assert "chiffres trouvés" in synthese and "Les chiffres de 2025 manquent" in synthese

    assert statuts_mission(events) == ["PLANNING", "RUNNING", "EVALUATING", "RUNNING", "COMPLETED"]
    evaluation = next(e for e in events if e.type == EventType.EVALUATION_DONE)
    assert evaluation.payload["new_tasks"][0]["id"] == "t3"


async def test_sufficient_verdict_ignores_proposed_tasks():
    llm = ScriptedLLM([
        plan_response(task("t1")),
        answer("Résultat de t1"),
        verdict(True, new_tasks=[nouvelle_tache("Étape inutile proposée quand même")], score=9),
        answer("# Synthèse"),
    ])
    result = await mission(llm)
    assert [t.id for t in result.plan.tasks] == ["t1"]
    assert result.status == MissionStatus.COMPLETED


async def test_only_one_evaluation_by_default():
    llm = ScriptedLLM([
        plan_response(task("t1")),
        answer("Résultat de t1"),
        verdict(False, gaps=["lacune"], new_tasks=[nouvelle_tache("Combler la lacune repérée")]),
        answer("Résultat de t2"),
        answer("# Synthèse"),
    ])
    events = []
    result = await mission(llm, events=events)
    assert result.final_answer == "# Synthèse"
    assert sum(1 for e in events if e.type == EventType.EVALUATION_DONE) == 1


async def test_evaluator_failure_does_not_fail_the_mission():
    llm = ScriptedLLM([
        plan_response(task("t1")),
        answer("Résultat de t1"),
        answer("pas du JSON"), answer("toujours pas du JSON"),
        answer("# Synthèse"),
    ])
    events = []
    result = await mission(llm, events=events)
    assert result.status == MissionStatus.COMPLETED
    evaluation = next(e for e in events if e.type == EventType.EVALUATION_DONE)
    assert "Évaluation impossible" in evaluation.payload["error"]


async def test_no_evaluation_without_budget_for_a_new_task():
    llm = ScriptedLLM([
        plan_response(task("t1")),
        tool_request("1 + 1"), answer("Résultat de t1"),
        answer("# Synthèse"),
    ])
    events = []
    result = await mission(llm, limits=AgentLimits(max_iterations=3), events=events)
    assert result.status == MissionStatus.COMPLETED
    assert "EVALUATING" not in statuts_mission(events)


async def test_number_of_added_tasks_is_limited_by_remaining_iterations():
    llm = ScriptedLLM([
        plan_response(task("t1")),
        answer("Résultat de t1"),
        verdict(False, new_tasks=[nouvelle_tache("Première étape complémentaire"),
                                  nouvelle_tache("Deuxième étape complémentaire")]),
        answer("Résultat de t2"),
        answer("# Synthèse"),
    ])
    result = await mission(llm, limits=AgentLimits(max_iterations=4))
    assert [t.id for t in result.plan.tasks] == ["t1", "t2"]
    assert "au plus 1 étape" in llm.calls[2][0][-1].content


def test_evaluation_instruction_shows_status_results_and_budget():
    plan = Plan.depuis_brouillon("Mission", PlanDraft(tasks=[task("t1"), task("t2")]))
    demarrer_tache(plan.trouver_tache("t1"))
    terminer_tache(plan.trouver_tache("t1"), "Le résultat de t1")
    plan.trouver_tache("t2").status = StepStatus.FAILED
    plan.trouver_tache("t2").error = "page inaccessible"

    consigne = construire_consigne_evaluation(plan, max_nouvelles_taches=2, iterations_restantes=10,
                                              recherches_restantes=4)
    assert "[t1] (DONE)" in consigne and "Le résultat de t1" in consigne
    assert "[t2] (FAILED)" in consigne and "page inaccessible" in consigne
    assert "au plus 2 étape" in consigne and "Recherches web restantes : 4" in consigne


def appel(call_id: str, name: str) -> Message:
    return Message(role="assistant", tool_calls=[ToolCall(id=call_id, name=name)])


def resultat(call_id: str, output: dict) -> Message:
    return Message(role="tool", tool_call_id=call_id,
                   content=json.dumps({"success": True, "output": output}, ensure_ascii=False))


PAGE = {"source_id": "S3", "title": "Article sur GraphRAG", "content": "texte " * 1_000}


def test_old_long_results_are_compacted_recent_ones_kept():
    messages = [
        Message(role="system", content="système"), Message(role="user", content="consigne"),
        appel("c1", "web_fetch"), resultat("c1", PAGE),
        appel("c2", "web_fetch"), resultat("c2", PAGE),
        appel("c3", "web_fetch"), resultat("c3", PAGE),
    ]
    economise = compacter_anciens_resultats(messages, taille_max=0)

    assert economise > 5_000
    assert messages[3].content.startswith(MARQUEUR_COMPACTE)
    assert "extract_content(source_id='S3'" in messages[3].content
    assert messages[3].tool_call_id == "c1"
    assert "texte texte" in messages[5].content and "texte texte" in messages[7].content
    assert compacter_anciens_resultats(messages, taille_max=0) == 0


def test_small_conversation_is_not_compacted_to_keep_the_cache():
    messages = [appel("c1", "web_fetch"), resultat("c1", PAGE), appel("c2", "web_fetch"),
                resultat("c2", PAGE), appel("c3", "web_fetch")]
    assert compacter_anciens_resultats(messages) == 0
    assert "texte texte" in messages[1].content


def test_short_results_and_search_results_summary():
    recherche = {"results": [{"source_id": f"S{i}", "title": f"Titre {i}", "url": f"https://ex.org/{i}",
                              "snippet": "extrait " * 60} for i in range(1, 6)]}
    messages = [
        appel("c1", "calculator"), resultat("c1", {"result": 42}),
        appel("c2", "web_search"), resultat("c2", recherche),
        appel("c3", "calculator"), resultat("c3", {"result": 1}),
        appel("c4", "calculator"),
    ]
    compacter_anciens_resultats(messages, taille_max=0)
    assert '"result": 42' in messages[1].content
    assert messages[3].content.startswith(MARQUEUR_COMPACTE)
    assert "[S5] Titre 5 — https://ex.org/5" in messages[3].content
    assert "extrait extrait" not in messages[3].content


class LongArguments(ToolArguments):
    pass


async def long_page(arguments: LongArguments) -> dict:
    return PAGE


async def test_agent_loop_sends_compacted_conversation_to_llm():
    registry = creer_registre_par_defaut()
    registry.enregistrer(Tool(name="long_page", description="Page longue", arguments_model=LongArguments,
                              handler=long_page))

    def lire(call_id):
        return LLMResponse(tool_calls=[ToolCall(id=call_id, name="long_page")],
                           usage=TokenUsage(input_tokens=10, output_tokens=10))

    llm = ScriptedLLM([lire(f"c{i}") for i in range(1, 9)] + [answer("Fini")])
    events = []
    result = await lancer_boucle_agent("consigne", llm, registry, AgentLimits(), handlers=[events.append])

    assert result.final_answer == "Fini"
    dernier_envoi = llm.calls[-1][0]
    resultats = [m for m in dernier_envoi if m.role == "tool"]
    assert resultats[0].content.startswith(MARQUEUR_COMPACTE)
    assert not resultats[-1].content.startswith(MARQUEUR_COMPACTE)
    assert not resultats[-2].content.startswith(MARQUEUR_COMPACTE)
    assert not any(m.content.startswith(MARQUEUR_COMPACTE) for m in llm.calls[5][0] if m.role == "tool")
    assert any(e.type == EventType.CONTEXT_COMPACTED for e in events)
