import pytest
from pydantic import BaseModel

from research_agent.config import lire_config
from research_agent.core.agent_loop import AgentLimits, StopReason, lancer_boucle_agent
from research_agent.core.state import MissionStatus
from research_agent.core.exceptions import LLMConfigurationError
from research_agent.llm.base import Message, ToolSpec
from research_agent.llm.factory import creer_client_llm
from research_agent.llm.structured import generer_reponse_structuree
from research_agent.planning.planner import creer_plan
from research_agent.tools.executor import ToolBudget, executer_outil
from research_agent.tools.registry import creer_registre_par_defaut

pytestmark = pytest.mark.live


@pytest.fixture
async def client():
    try:
        llm = creer_client_llm(lire_config())
    except LLMConfigurationError as error:
        pytest.skip(f"LLM non configuré : {error}")
    yield llm
    await llm.aclose()


async def test_live_simple_chat(client):
    response = await client.chat(
        [Message(role="user", content="Réponds seulement par le mot : pong")],
        max_output_tokens=10,
    )
    assert "pong" in (response.content or "").lower()
    assert response.usage.input_tokens > 0
    assert response.usage.output_tokens > 0


class Capital(BaseModel):
    country: str
    capital: str


async def test_live_structured_output(client):
    result, usage = await generer_reponse_structuree(
        client, [Message(role="user", content="Donne la capitale du Rwanda.")], Capital
    )
    assert result.capital.lower() == "kigali"
    assert usage.total_tokens > 0


async def test_live_tool_call(client):
    calculator = ToolSpec(
        name="calculator",
        description="Évalue une expression arithmétique.",
        parameters={
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    )
    response = await client.chat(
        [Message(role="user", content="Utilise l'outil calculator pour calculer 1234 * 5678.")],
        tools=[calculator],
    )
    assert response.tool_calls, f"aucun appel d'outil, réponse : {response.content}"
    call = response.tool_calls[0]
    assert call.name == "calculator"
    assert call.parsing_error is None
    assert "1234" in call.arguments["expression"]


async def test_live_full_tool_round_trip_with_registry(client):
    registry = creer_registre_par_defaut()
    messages = [Message(role="user", content=(
        "Le salaire passe de 1850 à 2312. Calcule l'augmentation en pourcentage "
        "avec l'outil calculator, puis donne le résultat arrondi à 2 décimales."))]

    first = await client.chat(messages, tools=registry.descriptions_outils())
    assert first.tool_calls, f"aucun appel d'outil : {first.content}"
    messages.append(first.en_message())
    for tool_call in first.tool_calls:
        result = await executer_outil(tool_call, registry, ToolBudget(max_searches=0))
        assert result.success, result.error
        messages.append(result.en_message())

    final = await client.chat(messages, tools=registry.descriptions_outils())
    assert "24.97" in (final.content or "").replace(",", ".")


async def test_live_agent_loop_completes_a_multi_step_calculation(client):
    result = await lancer_boucle_agent(
        "Un prix passe de 1200 à 1500, puis baisse de 10%. Quel est le prix final ? "
        "Utilise calculator.",
        client, creer_registre_par_defaut(), AgentLimits(max_iterations=6, max_total_tokens=20_000),
    )
    assert result.status == MissionStatus.COMPLETED, result.error
    assert result.tool_calls >= 1
    assert "1350" in (result.final_answer or "").replace(" ", "").replace("\u202f", "")


async def test_live_forced_final_answer_without_tools_is_accepted_by_api(client):
    result = await lancer_boucle_agent(
        "Calcule UNE PAR UNE, avec un appel calculator séparé à chaque fois et en attendant "
        "chaque résultat : 17*23, puis 391*2, puis 782-100. Donne ensuite les trois résultats.",
        client, creer_registre_par_defaut(), AgentLimits(max_iterations=2, max_total_tokens=20_000),
    )
    assert result.iterations == 2
    assert result.stop_reason in (StopReason.MAX_ITERATIONS, StopReason.FINAL_ANSWER)
    assert result.status == MissionStatus.COMPLETED, result.error
    assert result.final_answer


async def test_live_planner_produces_valid_plan(client):
    plan, usage = await creer_plan(
        "Analyse le marché du Machine Learning Engineering au Sénégal, au Ghana et au Rwanda.",
        client,
    )
    assert 2 <= len(plan.tasks) <= 8
    descriptions = " ".join(t.description for t in plan.tasks).lower()
    for country in ("sénégal", "ghana", "rwanda"):
        assert country in descriptions
    assert usage.total_tokens > 0


@pytest.fixture
async def research_session():
    import httpx

    from research_agent.research.engine import ResearchSession
    from research_agent.tools.search.factory import SearchConfigurationError, creer_fournisseur_recherche

    http_client = httpx.AsyncClient(timeout=15)
    try:
        provider = creer_fournisseur_recherche(lire_config(), http_client)
    except SearchConfigurationError as error:
        await http_client.aclose()
        pytest.skip(f"Recherche non configurée : {error}")
    yield ResearchSession(provider, http_client)
    await http_client.aclose()


async def test_live_tavily_search(research_session):
    output = await research_session.rechercher_sur_web("GraphRAG Microsoft knowledge graph retrieval", 3)
    assert output["results"], output
    assert all(r["url"].startswith("http") for r in output["results"])


async def test_live_fetch_and_evidence_on_real_page(research_session):
    output = await research_session.lire_page("https://microsoft.github.io/graphrag/")
    source = research_session.sources[output["source_id"]]
    assert source.fetch_status == "OK" and source.char_count > 500
    text = research_session.page_texts[source.id]
    real_quote = next(line for line in text.split("\n") if len(line) > 80)[:120]
    assert research_session.enregistrer_preuve(source.id, "Définition du RAG", real_quote)["status"] == "vérifiée"
    with pytest.raises(Exception, match="introuvable"):
        research_session.enregistrer_preuve(source.id, "Faux", "GraphRAG was invented in 1987 by a team in Dakar.")
