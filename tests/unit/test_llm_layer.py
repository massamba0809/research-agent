import json

import httpx
import pytest
from tenacity import wait_none
from pydantic import BaseModel

from research_agent.config import Settings
from research_agent.core.exceptions import (
    LLMAuthenticationError,
    LLMCapabilityError,
    LLMConfigurationError,
    LLMRequestError,
    LLMResponseError,
)
from research_agent.llm.base import Message, ModelCapabilities, TokenUsage, ToolSpec
from research_agent.llm.factory import creer_client_llm
from research_agent.llm.openai_adapter import (
    OpenAICompatibleClient,
    parse_chat_completion,
    parse_tool_call,
)
from research_agent.llm.structured import generer_reponse_structuree


def completion(content=None, tool_calls=None, usage=None) -> dict:
    message = {"role": "assistant", "content": content}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "model": "fake-model",
        "choices": [{"index": 0, "message": message,
                     "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": usage or {"prompt_tokens": 10, "completion_tokens": 5},
    }


def make_client(handler, capabilities=None, **kwargs) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(
        provider_name="fake",
        base_url="https://llm.test",
        api_key="sk-test",
        model="fake-model",
        capabilities=capabilities or ModelCapabilities(tool_calling=True, json_mode=True),
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        **kwargs,
    )


@pytest.fixture(autouse=True)
def no_wait_between_retries(monkeypatch):
    monkeypatch.setattr(OpenAICompatibleClient._post_with_retry.retry, "wait", wait_none())


async def test_chat_sends_expected_request_and_parses_answer():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers["Authorization"]
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion(
            "Bonjour", usage={"prompt_tokens": 12, "completion_tokens": 3,
                              "prompt_cache_hit_tokens": 8}))

    client = make_client(handler, extra_body={"thinking": {"type": "disabled"}})
    response = await client.chat([Message(role="user", content="Salut")], temperature=0)

    assert captured["url"] == "https://llm.test/chat/completions"
    assert captured["auth"] == "Bearer sk-test"
    assert captured["body"]["messages"] == [{"role": "user", "content": "Salut"}]
    assert captured["body"]["thinking"] == {"type": "disabled"}
    assert captured["body"]["temperature"] == 0
    assert response.content == "Bonjour"
    assert response.usage == TokenUsage(input_tokens=12, output_tokens=3, cached_input_tokens=8)


async def test_tool_call_is_parsed_and_tools_are_sent():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion(tool_calls=[{
            "id": "call_1", "type": "function",
            "function": {"name": "calculator", "arguments": '{"expression": "2+2"}'}}]))

    tool = ToolSpec(name="calculator", description="Calcule",
                    parameters={"type": "object", "properties": {"expression": {"type": "string"}}})
    response = await make_client(handler).chat([Message(role="user", content="2+2 ?")], tools=[tool])

    assert captured["body"]["tools"][0]["function"]["name"] == "calculator"
    assert response.finish_reason == "tool_calls"
    call = response.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("call_1", "calculator", {"expression": "2+2"})
    assert call.parsing_error is None


def test_invalid_tool_arguments_are_reported_not_crashing():
    call = parse_tool_call({"id": "c", "function": {"name": "x", "arguments": "{pas du json"}})
    assert call.arguments == {}
    assert "JSON invalide" in call.parsing_error


async def test_tool_result_conversation_round_trip():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion("4"))

    first = completion(tool_calls=[{"id": "call_1", "type": "function",
                                    "function": {"name": "calculator", "arguments": '{"expression":"2+2"}'}}])
    assistant_message = parse_chat_completion(first).en_message()

    history = [
        Message(role="user", content="2+2 ?"),
        assistant_message,
        Message(role="tool", tool_call_id="call_1", content='{"result": 4}'),
    ]
    await make_client(handler).chat(history)

    sent = captured["body"]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == '{"expression":"2+2"}'
    assert sent[2] == {"role": "tool", "content": '{"result": 4}', "tool_call_id": "call_1"}


async def test_tools_refused_when_model_lacks_capability():
    client = make_client(lambda r: httpx.Response(200, json=completion("x")),
                         capabilities=ModelCapabilities(tool_calling=False))
    with pytest.raises(LLMCapabilityError):
        await client.chat([Message(role="user", content="x")],
                          tools=[ToolSpec(name="t", description="d", parameters={})])


async def test_authentication_error_is_not_retried():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(401, json={"error": "invalid key"})

    with pytest.raises(LLMAuthenticationError):
        await make_client(handler).chat([Message(role="user", content="x")])
    assert len(calls) == 1


async def test_rate_limit_is_retried_then_succeeds():
    responses = [httpx.Response(429), httpx.Response(503), httpx.Response(200, json=completion("ok"))]
    response = await make_client(lambda r: responses.pop(0)).chat(
        [Message(role="user", content="x")])
    assert response.content == "ok"


async def test_network_errors_give_up_after_max_retries():
    calls = []

    def handler(request):
        calls.append(1)
        raise httpx.ConnectTimeout("timeout")

    with pytest.raises(LLMRequestError, match="3 tentatives"):
        await make_client(handler).chat([Message(role="user", content="x")])
    assert len(calls) == 3


async def test_bad_request_fails_immediately_with_details():
    with pytest.raises(LLMRequestError, match="Model Not Exist"):
        await make_client(lambda r: httpx.Response(400, text="Model Not Exist")).chat(
            [Message(role="user", content="x")])


async def test_unexpected_response_shape_raises_response_error():
    with pytest.raises(LLMResponseError):
        await make_client(lambda r: httpx.Response(200, json={"oops": True})).chat(
            [Message(role="user", content="x")])


class Capital(BaseModel):
    country: str
    capital: str


async def test_structured_output_valid_first_try():
    captured = {}

    def handler(request):
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=completion('{"country": "Sénégal", "capital": "Dakar"}'))

    result, usage = await generer_reponse_structuree(
        make_client(handler), [Message(role="user", content="Capitale du Sénégal ?")], Capital)

    assert result == Capital(country="Sénégal", capital="Dakar")
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in captured["body"]["messages"][0]["content"]
    assert usage.input_tokens == 10


async def test_structured_output_retries_with_error_feedback():
    bodies = []
    answers = ['{"country": "Sénégal"}', '{"country": "Sénégal", "capital": "Dakar"}']

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=completion(answers.pop(0)))

    result, usage = await generer_reponse_structuree(
        make_client(handler), [Message(role="user", content="?")], Capital)

    assert result.capital == "Dakar"
    assert "invalide" in bodies[1]["messages"][-1]["content"]
    assert usage.input_tokens == 20


async def test_structured_output_without_json_mode_accepts_code_fence():
    def handler(request):
        assert "response_format" not in json.loads(request.content)
        return httpx.Response(200, json=completion('```json\n{"country": "Ghana", "capital": "Accra"}\n```'))

    client = make_client(handler, capabilities=ModelCapabilities(tool_calling=True, json_mode=False))
    result, _ = await generer_reponse_structuree(client, [Message(role="user", content="?")], Capital)
    assert result.capital == "Accra"


async def test_structured_output_gives_up_on_empty_answers():
    client = make_client(lambda r: httpx.Response(200, json=completion("   ")))
    with pytest.raises(LLMResponseError, match="vide"):
        await generer_reponse_structuree(client, [Message(role="user", content="?")], Capital)


def test_factory_builds_deepseek_client_with_defaults():
    client = creer_client_llm(Settings(llm_provider="deepseek", deepseek_api_key="sk-x", _env_file=None))
    assert client.provider_name == "deepseek"
    assert client.model == "deepseek-flash"
    assert client.capabilities.tool_calling
    assert client.pricing is not None


def test_factory_requires_api_key():
    with pytest.raises(LLMConfigurationError, match="DEEPSEEK_API_KEY"):
        creer_client_llm(Settings(llm_provider="deepseek", deepseek_api_key=None, _env_file=None))


@pytest.mark.parametrize("provider", ["openai", "inconnu"])
def test_factory_rejects_unavailable_providers(provider):
    with pytest.raises(LLMConfigurationError):
        creer_client_llm(Settings(llm_provider=provider, _env_file=None))


def test_cost_estimate_counts_cached_tokens_separately():
    client = creer_client_llm(Settings(llm_provider="deepseek", deepseek_api_key="sk-x", _env_file=None))
    usage = TokenUsage(input_tokens=1_000_000, cached_input_tokens=500_000, output_tokens=1_000_000)
    assert client.estimer_cout(usage) == pytest.approx(0.15 + 0.003 + 1.20)
