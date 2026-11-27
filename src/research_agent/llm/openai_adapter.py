import json
from typing import Any

import httpx
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from research_agent.core.exceptions import (
    LLMAuthenticationError,
    LLMRequestError,
    LLMResponseError,
)
from research_agent.llm.base import (
    LLMClient,
    LLMResponse,
    Message,
    ModelCapabilities,
    ModelPricing,
    TokenUsage,
    ToolCall,
    ToolSpec,
)

# codes http pour lesquels on peut réessayer
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
MAX_TENTATIVES = 3


# erreur passagère, on pourra réessayer
class _TemporaryHTTPError(Exception):
    pass


# client pour toutes les api au format openai
class OpenAICompatibleClient(LLMClient):
    def __init__(
        self,
        *,
        provider_name: str,
        base_url: str,
        api_key: str,
        model: str,
        capabilities: ModelCapabilities,
        pricing: ModelPricing | None = None,
        extra_body: dict[str, Any] | None = None,
        timeout_seconds: float = 60,
        http_client: httpx.AsyncClient | None = None,
    ) -> None:
        super().__init__(provider_name, model, capabilities, pricing)
        self.extra_body = extra_body or {}
        self._http = http_client or httpx.AsyncClient(timeout=timeout_seconds)
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._headers = {"Authorization": f"Bearer {api_key}"}

    # on envoie la conversation au modèle et on lit la réponse
    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        self.verifier_capacites(tools, json_mode)
        body = self._build_request_body(messages, tools, json_mode, temperature, max_output_tokens)
        try:
            data = await self._post_with_retry(body)
        except _TemporaryHTTPError as error:
            raise LLMRequestError(
                f"{self.provider_name} : échec après {MAX_TENTATIVES} tentatives ({error})"
            ) from error
        return parse_chat_completion(data)

    async def aclose(self) -> None:
        await self._http.aclose()


    # on prépare le json de la requête
    def _build_request_body(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None,
        json_mode: bool,
        temperature: float | None,
        max_output_tokens: int | None,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [message_to_openai(m) for m in messages],
            **self.extra_body,
        }
        if tools:
            body["tools"] = [tool_to_openai(t) for t in tools]
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if temperature is not None:
            body["temperature"] = temperature
        if max_output_tokens is not None:
            body["max_tokens"] = max_output_tokens
        return body


    # on réessaie 3 fois si le serveur ne répond pas
    @retry(
        stop=stop_after_attempt(MAX_TENTATIVES),
        wait=wait_exponential(multiplier=1, max=20),
        retry=retry_if_exception_type(_TemporaryHTTPError),
        reraise=True,
    )
    async def _post_with_retry(self, body: dict[str, Any]) -> dict[str, Any]:
        return await self._post_once(body)

    # un seul envoi de la requête http
    async def _post_once(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            response = await self._http.post(self._url, json=body, headers=self._headers)
        except (httpx.TimeoutException, httpx.TransportError) as error:
            raise _TemporaryHTTPError(f"erreur réseau : {type(error).__name__}") from error

        # clé api refusée, inutile de réessayer
        if response.status_code in (401, 403):
            raise LLMAuthenticationError(
                f"{self.provider_name} a refusé la clé API (HTTP {response.status_code}). "
                "Vérifiez la clé dans le fichier .env."
            )
        if response.status_code in RETRYABLE_STATUS_CODES:
            raise _TemporaryHTTPError(f"HTTP {response.status_code}")
        if response.status_code >= 400:
            raise LLMRequestError(
                f"{self.provider_name} : HTTP {response.status_code} : {response.text[:500]}"
            )
        try:
            return response.json()
        except ValueError as error:
            raise LLMResponseError(f"{self.provider_name} : réponse non JSON") from error


# on transforme nos messages au format openai
def message_to_openai(message: Message) -> dict[str, Any]:
    result: dict[str, Any] = {"role": message.role, "content": message.content}
    if message.tool_calls:
        result["tool_calls"] = [
            {
                "id": call.id,
                "type": "function",
                "function": {
                    "name": call.name,
                    "arguments": call.raw_arguments or json.dumps(call.arguments),
                },
            }
            for call in message.tool_calls
        ]
    if message.tool_call_id:
        result["tool_call_id"] = message.tool_call_id
    if message.reasoning_content:
        result["reasoning_content"] = message.reasoning_content
    return result


# on transforme un outil au format openai
def tool_to_openai(tool: ToolSpec) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


# on lit un appel d'outil renvoyé par le modèle
def parse_tool_call(raw: dict[str, Any]) -> ToolCall:
    function = raw.get("function") or {}
    raw_arguments = function.get("arguments") or "{}"
    arguments: dict[str, Any] = {}
    parsing_error = None
    # les arguments arrivent en texte json, on les décode
    try:
        parsed = json.loads(raw_arguments)
        if isinstance(parsed, dict):
            arguments = parsed
        else:
            parsing_error = "les arguments doivent être un objet JSON"
    except json.JSONDecodeError as error:
        parsing_error = f"JSON invalide : {error}"
    return ToolCall(
        id=raw.get("id", ""),
        name=function.get("name", ""),
        arguments=arguments,
        raw_arguments=raw_arguments,
        parsing_error=parsing_error,
    )


# on lit le nombre de tokens utilisés
def parse_usage(raw_usage: dict[str, Any] | None) -> TokenUsage:
    usage = raw_usage or {}
    # deepseek donne les tokens lus depuis son cache
    cached = usage.get("prompt_cache_hit_tokens")
    return TokenUsage(
        input_tokens=usage.get("prompt_tokens", 0),
        output_tokens=usage.get("completion_tokens", 0),
        cached_input_tokens=cached or 0,
    )


# on convertit la réponse brute en LLMResponse
def parse_chat_completion(data: dict[str, Any]) -> LLMResponse:
    try:
        choice = data["choices"][0]
        message = choice["message"]
    except (KeyError, IndexError, TypeError) as error:
        raise LLMResponseError(f"Format de réponse inattendu : {str(data)[:300]}") from error
    return LLMResponse(
        content=message.get("content"),
        tool_calls=[parse_tool_call(tc) for tc in message.get("tool_calls") or []],
        reasoning_content=message.get("reasoning_content"),
        usage=parse_usage(data.get("usage")),
        finish_reason=choice.get("finish_reason"),
        model=data.get("model", ""),
    )
