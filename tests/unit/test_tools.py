import asyncio

import pytest
from pydantic import Field

from research_agent.core.exceptions import ToolExecutionError, ToolRegistrationError
from research_agent.llm.base import ToolCall
from research_agent.tools.base import Tool, ToolArguments, ToolErrorType, ToolResult
from research_agent.tools.calculator import outil_calculatrice, evaluer_expression
from research_agent.tools.executor import ToolBudget, executer_outil
from research_agent.tools.registry import ToolRegistry, creer_registre_par_defaut


@pytest.mark.parametrize("expression, expected", [
    ("2 + 3 * 4", 14),
    ("(2 + 3) * 4", 20),
    ("(4.2 - 3.5) / 3.5 * 100", pytest.approx(20.0)),
    ("-5 + 2", -3),
    ("2 ** 10", 1024),
    ("17 // 5", 3),
    ("17 % 5", 2),
    ("sqrt(16) + abs(-3)", 7.0),
    ("round(3.14159, 2)", 3.14),
    ("max(3, 8, 1) - min(4, 2)", 6),
])
def test_calculator_valid_expressions(expression, expected):
    assert evaluer_expression(expression) == expected


@pytest.mark.parametrize("dangerous", [
    "__import__('os').system('echo pirate')",
    "open('/etc/passwd').read()",
    "(1).__class__",
    "x + 1",
    "[1, 2, 3]",
    "lambda: 1",
    "True + 1",
    "'a' * 3",
])
def test_calculator_rejects_non_arithmetic_code(dangerous):
    with pytest.raises(ToolExecutionError):
        evaluer_expression(dangerous)


@pytest.mark.parametrize("expression, message", [
    ("1 / 0", "zéro"),
    ("9 ** 9 ** 9", "trop grand"),
    ("10.0 ** 400", "trop grand"),
    ("2 +", "invalide"),
    ("sqrt(-1)", "sqrt"),
    ("1" * 201, "trop longue"),
])
def test_calculator_errors_are_explained(expression, message):
    with pytest.raises(ToolExecutionError, match=message):
        evaluer_expression(expression)


def test_tool_spec_is_generated_from_pydantic_model():
    spec = outil_calculatrice.en_description_llm()
    assert spec.name == "calculator"
    assert spec.parameters["required"] == ["expression"]
    assert spec.parameters["additionalProperties"] is False


def test_invalid_tool_name_is_rejected():
    with pytest.raises(ToolRegistrationError):
        Tool(name="Mon Outil!", description="d", arguments_model=ToolArguments, handler=_noop)


def test_registry_rejects_duplicate_and_filters_specs():
    registry = creer_registre_par_defaut()
    with pytest.raises(ToolRegistrationError):
        registry.enregistrer(outil_calculatrice)
    assert [s.name for s in registry.descriptions_outils()] == ["calculator"]
    assert registry.descriptions_outils(only={"web_search"}) == []


async def _noop(arguments):
    return {}


class SearchArguments(ToolArguments):
    query: str = Field(min_length=1)


async def _fake_search(arguments: SearchArguments) -> dict:
    return {"results": [f"résultat pour {arguments.query}"]}


async def _slow(arguments) -> dict:
    await asyncio.sleep(5)
    return {}


async def _buggy(arguments) -> dict:
    raise KeyError("secret_internal_detail")


def make_registry() -> ToolRegistry:
    registry = creer_registre_par_defaut()
    registry.enregistrer(Tool(name="fake_search", description="Recherche factice",
                           arguments_model=SearchArguments, handler=_fake_search,
                           counts_as_search=True))
    registry.enregistrer(Tool(name="slow_tool", description="Lent", arguments_model=ToolArguments,
                           handler=_slow, timeout_seconds=0.05))
    registry.enregistrer(Tool(name="buggy_tool", description="Bug", arguments_model=ToolArguments,
                           handler=_buggy))
    return registry


def call(name: str, **arguments) -> ToolCall:
    return ToolCall(id="call_1", name=name, arguments=arguments)


async def test_successful_execution():
    result = await executer_outil(call("calculator", expression="6 * 7"), make_registry(), ToolBudget(5))
    assert result.success
    assert result.output == {"expression": "6 * 7", "result": 42}


async def test_unknown_tool_lists_available_tools():
    result = await executer_outil(call("delete_files"), make_registry(), ToolBudget(5))
    assert result.error_type == ToolErrorType.UNKNOWN_TOOL
    assert "calculator" in result.error


async def test_unparseable_arguments_are_rejected():
    bad_call = ToolCall(id="c", name="calculator", raw_arguments="{oops",
                        parsing_error="JSON invalide")
    result = await executer_outil(bad_call, make_registry(), ToolBudget(5))
    assert result.error_type == ToolErrorType.INVALID_ARGUMENTS


async def test_missing_and_invented_arguments_are_rejected():
    missing = await executer_outil(call("calculator"), make_registry(), ToolBudget(5))
    assert missing.error_type == ToolErrorType.INVALID_ARGUMENTS
    assert "expression" in missing.error

    invented = await executer_outil(call("calculator", expression="1+1", precision=3),
                                  make_registry(), ToolBudget(5))
    assert invented.error_type == ToolErrorType.INVALID_ARGUMENTS
    assert "precision" in invented.error


async def test_tool_not_allowed_in_current_context():
    result = await executer_outil(call("calculator", expression="1+1"), make_registry(),
                                ToolBudget(5), allowed_tools={"fake_search"})
    assert result.error_type == ToolErrorType.NOT_ALLOWED


async def test_search_budget_is_counted_and_enforced():
    registry, budget = make_registry(), ToolBudget(max_searches=2)
    for _ in range(2):
        assert (await executer_outil(call("fake_search", query="RAG"), registry, budget)).success
    third = await executer_outil(call("fake_search", query="RAG"), registry, budget)
    assert third.error_type == ToolErrorType.BUDGET_EXCEEDED
    assert budget.searches_used == 2

    assert (await executer_outil(call("calculator", expression="1+1"), registry, budget)).success


async def test_invalid_search_call_does_not_consume_budget():
    budget = ToolBudget(max_searches=1)
    await executer_outil(call("fake_search", query=""), make_registry(), budget)
    assert budget.searches_used == 0


async def test_timeout_is_reported():
    result = await executer_outil(call("slow_tool"), make_registry(), ToolBudget(5))
    assert result.error_type == ToolErrorType.TIMEOUT


async def test_expected_tool_error_message_is_given_to_llm():
    result = await executer_outil(call("calculator", expression="1/0"), make_registry(), ToolBudget(5))
    assert result.error_type == ToolErrorType.EXECUTION_ERROR
    assert "zéro" in result.error


async def test_unexpected_bug_does_not_leak_internal_details():
    result = await executer_outil(call("buggy_tool"), make_registry(), ToolBudget(5))
    assert result.error_type == ToolErrorType.EXECUTION_ERROR
    assert "KeyError" in result.error
    assert "secret_internal_detail" not in result.error


def test_tool_result_message_for_llm_is_truncated():
    result = ToolResult(call_id="c", tool_name="t", success=True, output={"text": "x" * 20_000})
    message = result.en_message()
    assert message.role == "tool" and message.tool_call_id == "c"
    assert len(message.content) < 8_100
    assert message.content.endswith("[résultat tronqué]")
