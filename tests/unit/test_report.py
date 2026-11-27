import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from research_agent.core.agent_loop import AgentLimits
from research_agent.core.events import EventType
from research_agent.core.exceptions import LLMRequestError
from research_agent.core.orchestrator import lancer_mission
from research_agent.core.state import FetchStatus, MissionStatus, StepStatus
from research_agent.llm.base import TokenUsage
from research_agent.planning.plan import Plan, PlanDraft, demarrer_tache, marquer_tache_echouee, terminer_tache
from research_agent.reporting.report_generator import (
    DonneesRapport,
    abaisser_titres,
    construire_rapport,
    ecrire_rapport,
    marquer_citations_invalides,
    rapport_possible,
    slugifier,
)
from research_agent.research.evidence import EvidenceRecord, SourceRecord
from research_agent.tools.registry import creer_registre_par_defaut

from fakes import ScriptedLLM, answer


def task(task_id: str, depends_on=()):
    return {"id": task_id, "description": f"Description de l'étape {task_id}",
            "expected_result": f"Résultat {task_id}", "depends_on": list(depends_on)}


def plan_response(*tasks):
    return answer(json.dumps({"tasks": list(tasks)}))


def source(source_id: str, status=FetchStatus.OK, error=None):
    return SourceRecord(id=source_id, url=f"https://site.test/{source_id}",
                        normalized_url=f"https://site.test/{source_id}", domain="site.test",
                        title=f"Titre {source_id}", fetch_status=status, error=error,
                        retrieved_at=datetime(2026, 11, 22, tzinfo=UTC))


def plan_deux_etapes() -> Plan:
    plan = Plan.depuis_brouillon("Mission test", PlanDraft(tasks=[task("t1"), task("t2")]))
    demarrer_tache(plan.trouver_tache("t1"))
    terminer_tache(plan.trouver_tache("t1"), "# Détail\nGraphRAG utilise un graphe [S1, E1]. Inventé [E7].")
    demarrer_tache(plan.trouver_tache("t2"))
    marquer_tache_echouee(plan.trouver_tache("t2"), "page inaccessible")
    return plan


def donnees(**changements) -> DonneesRapport:
    valeurs = dict(
        mission="Qu'est-ce que GraphRAG ?", status=MissionStatus.COMPLETED, plan=plan_deux_etapes(),
        mission_id=uuid.UUID("12345678-0000-0000-0000-000000000000"),
        synthese="# Réponse\nGraphRAG construit un graphe [S1]. Chiffre inventé [S1, S9]. Vu en recherche [S2].",
        sources=[source("S1"), source("S2", FetchStatus.PENDING), source("S3", FetchStatus.FAILED, "HTTP 403")],
        evidence=[EvidenceRecord(id="E1", source_id="S1", task_id="t1", claim="GraphRAG construit un graphe",
                                 quote="GraphRAG construit un\ngraphe de connaissances")],
        evaluation_gaps=["Pas de chiffres récents"], evaluations_done=1,
        iterations=7, tool_calls=12, searches_used=3,
        usage=TokenUsage(input_tokens=1000, output_tokens=200, cached_input_tokens=600), cost_usd=0.0123,
    )
    valeurs.update(changements)
    return DonneesRapport(**valeurs)


def test_invalid_citations_are_marked_and_listed():
    texte, invalides = marquer_citations_invalides(
        "Selon [S1] et [S1, S9] puis [S10; S2], [E1, E4]. Pas une citation : [note].", {"S1", "S2", "E1"})
    assert texte == "Selon [S1] et [S1, S9 ?] puis [S10 ?, S2], [E1, E4 ?]. Pas une citation : [note]."
    assert invalides == ["E4", "S9", "S10"]


def test_llm_headings_are_lowered_under_report_headings():
    assert abaisser_titres("# Titre\n## Sous-titre\ntexte # pas un titre") == \
        "### Titre\n#### Sous-titre\ntexte # pas un titre"


def test_slug_is_a_safe_file_name():
    assert slugifier("Qu'est-ce que le MCP d'Anthropic ?") == "qu-est-ce-que-le-mcp-d-anthropic"
    assert slugifier("???") == "mission"
    assert len(slugifier("mot " * 40)) <= 50


def test_report_contains_all_sections_built_by_the_program():
    rapport = construire_rapport(donnees())

    for titre in ["# Rapport de recherche", "## Synthèse", "## Résultats par étape",
                  "## Lacunes et limites", "## Sources", "## Méthodologie et consommation"]:
        assert titre in rapport
    assert "### Réponse" in rapport
    assert "[S1, S9 ?]" in rapport and "[S2 ?]" in rapport
    assert "[S1, E1]" in rapport and "[E7 ?]" in rapport
    assert "(marquées ?) : E7, S2, S9" in rapport
    assert "- **[S1]** [Titre S1](https://site.test/S1) — consultée le 2026-11-22" in rapport
    assert "[S3] https://site.test/S3 — HTTP 403" in rapport
    assert "1 autres résultats de recherche" in rapport
    assert "### t1 — Description de l'étape t1" in rapport
    assert "> « GraphRAG construit un graphe de connaissances »" in rapport
    assert "Étape t2 FAILED : page inaccessible" in rapport
    assert "Lacune repérée par l'évaluation : Pas de chiffres récents" in rapport
    assert "Tokens : 1200 (dont 600 en cache)" in rapport and "0.0123 $" in rapport
    assert "Rapport partiel" not in rapport


def test_failed_mission_gives_a_partial_report_without_synthesis():
    rapport = construire_rapport(donnees(status=MissionStatus.FAILED, synthese=None,
                                         error="Synthèse impossible : Budget de tokens épuisé."))
    assert "Rapport partiel" in rapport and "Budget de tokens épuisé" in rapport
    assert "Synthèse non rédigée" in rapport
    assert "GraphRAG utilise un graphe [S1, E1]." in rapport


def test_no_report_without_result_nor_evidence():
    plan = Plan.depuis_brouillon("Mission", PlanDraft(tasks=[task("t1")]))
    assert not rapport_possible(donnees(plan=plan, evidence=[]))
    assert rapport_possible(donnees(plan=plan))


def test_report_file_name_uses_short_id_and_slug(tmp_path):
    chemin = ecrire_rapport("# R\n", donnees(), tmp_path / "reports")
    assert chemin.name == "12345678_qu-est-ce-que-graphrag.md"
    assert chemin.read_text(encoding="utf-8") == "# R\n"


async def mission(llm, tmp_path, limits=None, events=None):
    return await lancer_mission("Mission rapport", llm, creer_registre_par_defaut(),
                                limits or AgentLimits(), max_evaluations=0,
                                handlers=[events.append] if events is not None else None,
                                reports_dir=tmp_path)


async def test_completed_mission_writes_its_report(tmp_path):
    llm = ScriptedLLM([plan_response(task("t1")), answer("Résultat de t1"), answer("# Synthèse finale")])
    events = []
    result = await mission(llm, tmp_path, events=events)

    assert result.status == MissionStatus.COMPLETED
    assert Path(result.report_path).parent == tmp_path
    rapport = Path(result.report_path).read_text(encoding="utf-8")
    assert "### Synthèse finale" in rapport and "Résultat de t1" in rapport
    assert any(e.type == EventType.REPORT_WRITTEN for e in events)
    assert "liste des sources" in llm.calls[-1][0][0].content


async def test_budget_exhausted_before_synthesis_still_writes_partial_report(tmp_path):
    llm = ScriptedLLM([plan_response(task("t1")), answer("Résultat de t1", tokens=500)])
    result = await mission(llm, tmp_path, limits=AgentLimits(max_total_tokens=100))

    assert result.status == MissionStatus.FAILED
    rapport = Path(result.report_path).read_text(encoding="utf-8")
    assert "Rapport partiel" in rapport and "Résultat de t1" in rapport


async def test_no_report_when_nothing_was_done(tmp_path):
    llm = ScriptedLLM([plan_response(task("t1")), LLMRequestError("panne")])
    result = await mission(llm, tmp_path)
    assert result.status == MissionStatus.FAILED and result.report_path is None
    assert list(tmp_path.iterdir()) == []


async def test_without_reports_dir_no_file_is_written(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    llm = ScriptedLLM([plan_response(task("t1")), answer("Résultat"), answer("Synthèse")])
    result = await lancer_mission("Mission", llm, creer_registre_par_defaut(), AgentLimits(),
                                  max_evaluations=0)
    assert result.report_path is None and list(tmp_path.iterdir()) == []
    assert result.plan.trouver_tache("t1").status == StepStatus.DONE
