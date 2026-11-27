import json
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict

from research_agent.core.exceptions import ToolRegistrationError
from research_agent.llm.base import Message, ToolSpec

# un nom d'outil en minuscules sans espaces
_VALID_TOOL_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


# les arguments en trop sont refusés
class ToolArguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


ToolHandler = Callable[[Any], Awaitable[dict[str, Any]]]


# un outil que le modèle peut appeler
@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    arguments_model: type[ToolArguments]
    handler: ToolHandler
    counts_as_search: bool = False
    timeout_seconds: float = 30

    # on vérifie le nom de l'outil à la création
    def __post_init__(self) -> None:
        if not _VALID_TOOL_NAME.match(self.name):
            raise ToolRegistrationError(f"Nom d'outil invalide : '{self.name}'")

    # description de l'outil pour le modèle
    def en_description_llm(self) -> ToolSpec:
        return ToolSpec(
            name=self.name,
            description=self.description,
            parameters=self.arguments_model.model_json_schema(),
        )


# les différents types d'erreurs d'un outil
class ToolErrorType(StrEnum):
    UNKNOWN_TOOL = "unknown_tool"
    INVALID_ARGUMENTS = "invalid_arguments"
    NOT_ALLOWED = "not_allowed"
    BUDGET_EXCEEDED = "budget_exceeded"
    TIMEOUT = "timeout"
    EXECUTION_ERROR = "execution_error"


MAX_CARACTERES_RESULTAT = 8_000


# le résultat d'un appel d'outil
class ToolResult(BaseModel):
    call_id: str
    tool_name: str
    success: bool
    output: dict[str, Any] | None = None
    error_type: ToolErrorType | None = None
    error: str | None = None

    # on transforme le résultat en texte json pour le modèle
    def en_texte_pour_llm(self, max_chars: int = MAX_CARACTERES_RESULTAT) -> str:
        if self.success:
            payload: dict[str, Any] = {"success": True, "output": self.output}
        else:
            payload = {"success": False, "error_type": self.error_type, "error": self.error}
        text = json.dumps(payload, ensure_ascii=False, default=str)
        # si c'est trop long on coupe
        if len(text) > max_chars:
            text = text[:max_chars] + " …[résultat tronqué]"
        return text

    def en_message(self) -> Message:
        return Message(role="tool", tool_call_id=self.call_id, content=self.en_texte_pour_llm())
