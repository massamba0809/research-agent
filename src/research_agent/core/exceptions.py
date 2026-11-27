# erreur de base du projet, les autres en héritent
class ResearchAgentError(Exception):
    pass


# la base de données ne répond pas
class DatabaseConnectionError(ResearchAgentError):
    pass


# erreurs liées au LLM
class LLMError(ResearchAgentError):
    pass


class LLMConfigurationError(LLMError):
    pass


class LLMCapabilityError(LLMError):
    pass


# la clé api est refusée
class LLMAuthenticationError(LLMError):
    pass


class LLMRequestError(LLMError):
    pass


class LLMResponseError(LLMError):
    pass


# erreurs liées aux outils
class ToolError(ResearchAgentError):
    pass


class ToolRegistrationError(ToolError):
    pass


class ToolExecutionError(ToolError):
    pass


# changement de statut pas autorisé
class InvalidTransitionError(ResearchAgentError):
    pass


# on ne trouve pas la mission demandée
class MissionNotFoundError(ResearchAgentError):
    pass


# la mission ne peut pas être reprise
class MissionNotResumableError(ResearchAgentError):
    pass
