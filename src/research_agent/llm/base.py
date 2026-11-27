from abc import ABC, abstractmethod
from typing import Any, Literal

from pydantic import BaseModel, Field

from research_agent.core.exceptions import LLMCapabilityError


# un appel d'outil demandé par le modèle
class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    raw_arguments: str = ""
    parsing_error: str | None = None


# un message de la conversation
class Message(BaseModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    reasoning_content: str | None = None


# la description d'un outil qu'on envoie au modèle
class ToolSpec(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]


# nombre de tokens utilisés par un appel
class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    cached_input_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    # on additionne deux compteurs de tokens
    def ajouter(self, autre: "TokenUsage") -> "TokenUsage":
        return TokenUsage(
            input_tokens=self.input_tokens + autre.input_tokens,
            output_tokens=self.output_tokens + autre.output_tokens,
            cached_input_tokens=self.cached_input_tokens + autre.cached_input_tokens,
        )


# la réponse renvoyée par le modèle
class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    reasoning_content: str | None = None
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: str | None = None
    model: str = ""

    # on transforme la réponse en message pour l'historique
    def en_message(self) -> Message:
        return Message(
            role="assistant",
            content=self.content,
            tool_calls=self.tool_calls,
            reasoning_content=self.reasoning_content,
        )


# ce que le modèle sait faire ou pas
class ModelCapabilities(BaseModel):
    tool_calling: bool = False
    json_mode: bool = False


# prix du modèle par million de tokens
class ModelPricing(BaseModel):
    input_per_million: float
    cached_input_per_million: float
    output_per_million: float


# classe de base que chaque client llm doit suivre
class LLMClient(ABC):
    def __init__(
        self,
        provider_name: str,
        model: str,
        capabilities: ModelCapabilities,
        pricing: ModelPricing | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.model = model
        self.capabilities = capabilities
        self.pricing = pricing

    @abstractmethod
    async def chat(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        json_mode: bool = False,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        pass

    async def aclose(self) -> None:
        pass

    # on vérifie que le modèle supporte ce qu'on lui demande
    def verifier_capacites(self, tools: list[ToolSpec] | None, json_mode: bool) -> None:
        if tools and not self.capabilities.tool_calling:
            raise LLMCapabilityError(
                f"Le modèle {self.provider_name}/{self.model} ne supporte pas les appels d'outils."
            )
        if json_mode and not self.capabilities.json_mode:
            raise LLMCapabilityError(
                f"Le modèle {self.provider_name}/{self.model} ne supporte pas le mode JSON."
            )

    # on calcule le prix d'un appel en dollars
    def estimer_cout(self, usage: TokenUsage) -> float | None:
        if self.pricing is None:
            return None
        # les tokens en cache coûtent moins cher
        uncached = usage.input_tokens - usage.cached_input_tokens
        return (
            uncached * self.pricing.input_per_million
            + usage.cached_input_tokens * self.pricing.cached_input_per_million
            + usage.output_tokens * self.pricing.output_per_million
        ) / 1_000_000
