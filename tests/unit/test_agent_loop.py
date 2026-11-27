import asyncio

import pytest

from research_agent.core.agent_loop import (
    CONSIGNE_DERNIERE_ITERATION,
    AgentLimits,
    StopReason,
    lancer_boucle_agent,
)
from research_agent.core.events import AgentEvent, EventType
from research_agent.core.exceptions import InvalidTransitionError, LLMRequestError
from research_agent.core.state import MissionStatus, valider_transition
from research_agent.llm.base import ModelPricing
from research_agent.tools.registry import creer_registre_par_defaut

from fakes import ScriptedLLM, answer, tool_request


async def run(llm, limits=None, events=None):
    return await lancer_boucle_agent(
        "Question de test", llm, creer_registre_par_defaut(), limits or AgentLimits(),
        handlers=[events.append] if events is not None else None,
    )


def test_allowed_and_forbidden_transitions():
    assert valider_transition(MissionStatus.PENDING, MissionStatus.RUNNING) == MissionStatus.RUNNING
    assert valider_transition(MissionStatus.PAUSED, MissionStatus.RUNNING) == MissionStatus.RUNNING
    with pytest.raises(InvalidTransitionError):
        valider_transition(MissionStatus.COMPLETED, MissionStatus.RUNNING)
    with pytest.raises(InvalidTransitionError):
        valider_transition(MissionStatus.PENDING, MissionStatus.COMPLETED)


async def test_direct_answer_without_tools():
    result = await run(ScriptedLLM([answer("Paris")]))
    assert result.status == MissionStatus.COMPLETED
    assert result.stop_reason == StopReason.FINAL_ANSWER
    assert result.final_answer == "Paris"
    assert result.iterations == 1 and result.tool_calls == 0


async def test_tool_call_then_final_answer():
    llm = ScriptedLLM([tool_request("6 * 7"), answer("La réponse est 42.")])
    result = await run(llm)

    assert result.status == MissionStatus.COMPLETED
    assert result.final_answer == "La réponse est 42."
    assert result.iterations == 2 and result.tool_calls == 1
    assert result.usage.total_tokens == 40
    second_call_messages, tools = llm.calls[1]
    tool_message = second_call_messages[-1]
    assert tool_message.role == "tool" and tool_message.tool_call_id == "c1"
    assert '"result": 42' in tool_message.content
    assert tools and tools[0].name == "calculator"


async def test_failed_tool_call_is_reported_to_llm_and_loop_continues():
    llm = ScriptedLLM([tool_request("1 / 0"), answer("Impossible : division par zéro.")])
    result = await run(llm)
    assert result.status == MissionStatus.COMPLETED
    assert '"success": false' in llm.calls[1][0][-1].content


async def test_empty_answer_triggers_a_nudge():
    llm = ScriptedLLM([answer("   "), answer("Voici la réponse.")])
    result = await run(llm)
    assert result.final_answer == "Voici la réponse."
    assert "vide" in llm.calls[1][0][-1].content


async def test_agent_that_never_stops_gets_forced_final_answer():
    def stubborn(tools):
        return tool_request("1 + 1") if tools else answer("Réponse partielle.")

    llm = ScriptedLLM([stubborn] * 10)
    result = await run(llm, AgentLimits(max_iterations=3))

    assert result.status == MissionStatus.COMPLETED
    assert result.stop_reason == StopReason.MAX_ITERATIONS
    assert result.final_answer == "Réponse partielle."
    assert result.iterations == 3
    last_messages, last_tools = llm.calls[-1]
    assert last_tools is None
    assert last_messages[-1].content == CONSIGNE_DERNIERE_ITERATION


async def test_no_answer_at_last_iteration_is_a_failure():
    llm = ScriptedLLM([tool_request("1+1"), answer("")])
    result = await run(llm, AgentLimits(max_iterations=2))
    assert result.status == MissionStatus.FAILED
    assert result.stop_reason == StopReason.MAX_ITERATIONS


async def test_token_budget_stops_the_loop():
    llm = ScriptedLLM([tool_request("1+1", tokens=60), answer("jamais atteint")])
    result = await run(llm, AgentLimits(max_total_tokens=100))
    assert result.status == MissionStatus.FAILED
    assert result.stop_reason == StopReason.TOKEN_BUDGET
    assert len(llm.calls) == 1


async def test_cost_budget_stops_the_loop():
    pricing = ModelPricing(input_per_million=1_000_000, cached_input_per_million=0,
                           output_per_million=0)
    llm = ScriptedLLM([tool_request("1+1", tokens=1), answer("jamais atteint")], pricing=pricing)
    result = await run(llm, AgentLimits(max_cost_usd=0.5))
    assert result.stop_reason == StopReason.COST_BUDGET
    assert result.cost_usd == pytest.approx(1.0)


async def test_global_timeout_stops_a_slow_llm():
    async def slow(tools):
        await asyncio.sleep(5)
        return answer("trop tard")

    result = await run(ScriptedLLM([slow]), AgentLimits(timeout_seconds=0.05))
    assert result.status == MissionStatus.FAILED
    assert result.stop_reason == StopReason.TIMEOUT


async def test_llm_error_fails_cleanly():
    result = await run(ScriptedLLM([LLMRequestError("API indisponible")]))
    assert result.status == MissionStatus.FAILED
    assert result.stop_reason == StopReason.LLM_ERROR
    assert "indisponible" in result.error


async def test_events_describe_the_run_in_order():
    events: list[AgentEvent] = []
    await run(ScriptedLLM([tool_request("2+2"), answer("4")]), events=events)
    types = [e.type for e in events]
    assert types == [
        EventType.STATUS_CHANGED,
        EventType.ITERATION_STARTED,
        EventType.LLM_RESPONSE,
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT,
        EventType.ITERATION_STARTED,
        EventType.LLM_RESPONSE,
        EventType.STATUS_CHANGED,
        EventType.FINAL_ANSWER,
    ]


async def test_broken_event_handler_does_not_stop_the_agent():
    def broken_handler(event):
        raise RuntimeError("bug d'affichage")

    result = await lancer_boucle_agent("q", ScriptedLLM([answer("ok")]), creer_registre_par_defaut(),
                                  AgentLimits(), handlers=[broken_handler])
    assert result.status == MissionStatus.COMPLETED
