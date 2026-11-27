import asyncio
import logging
from dataclasses import dataclass

from pydantic import ValidationError

from research_agent.core.exceptions import ToolExecutionError
from research_agent.llm.base import ToolCall
from research_agent.tools.base import Tool, ToolArguments, ToolErrorType, ToolResult
from research_agent.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


# compteur du nombre de recherches web faites
@dataclass
class ToolBudget:
    max_searches: int
    searches_used: int = 0

    @property
    def recherches_restantes(self) -> int:
        return max(0, self.max_searches - self.searches_used)


# on vérifie un appel d'outil puis on le lance
async def executer_outil(
    call: ToolCall,
    registry: ToolRegistry,
    budget: ToolBudget,
    allowed_tools: set[str] | None = None,
) -> ToolResult:
    # on cherche l'outil dans le registre
    tool = registry.trouver_outil(call.name)
    if tool is None:
        return resultat_echec(call, ToolErrorType.UNKNOWN_TOOL,
                              f"Outil inconnu '{call.name}'. Outils disponibles : {', '.join(registry.noms())}.")

    if call.parsing_error:
        return resultat_echec(call, ToolErrorType.INVALID_ARGUMENTS,
                              f"Arguments illisibles : {call.parsing_error}")
    # on valide les arguments avec pydantic
    try:
        arguments = tool.arguments_model.model_validate(call.arguments)
    except ValidationError as error:
        return resultat_echec(call, ToolErrorType.INVALID_ARGUMENTS, formater_erreur_validation(error))

    # certains outils sont interdits à certaines étapes
    if allowed_tools is not None and call.name not in allowed_tools:
        return resultat_echec(call, ToolErrorType.NOT_ALLOWED,
                              f"L'outil '{call.name}' n'est pas autorisé à cette étape.")

    # une recherche web consomme le budget
    if tool.counts_as_search:
        if budget.recherches_restantes <= 0:
            return resultat_echec(call, ToolErrorType.BUDGET_EXCEEDED,
                                  f"Budget de recherches épuisé ({budget.max_searches} max). "
                                  "Travaille avec les informations déjà collectées.")
        budget.searches_used += 1

    return await lancer_outil(tool, arguments, call)


# on lance l'outil avec une limite de temps
async def lancer_outil(tool: Tool, arguments: ToolArguments, call: ToolCall) -> ToolResult:
    try:
        output = await asyncio.wait_for(tool.handler(arguments), timeout=tool.timeout_seconds)
    except TimeoutError:
        return resultat_echec(call, ToolErrorType.TIMEOUT, f"L'outil a dépassé {tool.timeout_seconds}s.")
    except ToolExecutionError as error:
        return resultat_echec(call, ToolErrorType.EXECUTION_ERROR, str(error))
    except Exception as error:
        logger.exception("Erreur inattendue dans l'outil %s", call.name)
        return resultat_echec(call, ToolErrorType.EXECUTION_ERROR,
                              f"Erreur interne de l'outil ({type(error).__name__}).")
    return ToolResult(call_id=call.id, tool_name=call.name, success=True, output=output)


# on crée un résultat d'échec
def resultat_echec(call: ToolCall, error_type: ToolErrorType, message: str) -> ToolResult:
    logger.info("Appel d'outil refusé/échoué %s : %s (%s)", call.name, error_type, message)
    return ToolResult(call_id=call.id, tool_name=call.name, success=False,
                      error_type=error_type, error=message)


# on rend les erreurs de validation lisibles
def formater_erreur_validation(error: ValidationError) -> str:
    parts = []
    for detail in error.errors():
        location = ".".join(str(part) for part in detail["loc"]) or "arguments"
        parts.append(f"{location}: {detail['msg']}")
    return "Arguments invalides — " + " ; ".join(parts)
