from research_agent.core.exceptions import ToolRegistrationError
from research_agent.llm.base import ToolSpec
from research_agent.tools.base import Tool
from research_agent.tools.calculator import outil_calculatrice


# le registre garde tous les outils par nom
class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    # on ajoute un outil, sans doublon
    def enregistrer(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ToolRegistrationError(f"L'outil '{tool.name}' est déjà enregistré.")
        self._tools[tool.name] = tool

    def trouver_outil(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def noms(self) -> list[str]:
        return sorted(self._tools)

    # descriptions des outils à envoyer au modèle
    def descriptions_outils(self, only: set[str] | None = None) -> list[ToolSpec]:
        return [
            tool.en_description_llm()
            for name, tool in sorted(self._tools.items())
            if only is None or name in only
        ]


# registre de base avec la calculatrice
def creer_registre_par_defaut() -> ToolRegistry:
    registry = ToolRegistry()
    registry.enregistrer(outil_calculatrice)
    return registry
