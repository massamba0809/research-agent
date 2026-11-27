from research_agent.config import Settings, lire_config
from research_agent.core.exceptions import LLMConfigurationError
from research_agent.llm.base import LLMClient, ModelCapabilities, ModelPricing
from research_agent.llm.openai_adapter import OpenAICompatibleClient

DEEPSEEK_URL = "https://api.deepseek.com"
DEEPSEEK_MODELE_PAR_DEFAUT = "deepseek-flash"

# prix des modèles deepseek en dollars par million de tokens
PRIX_DEEPSEEK = {
    "deepseek-flash": ModelPricing(
        input_per_million=0.30, cached_input_per_million=0.006, output_per_million=1.20
    ),
    "deepseek-v4-pro": ModelPricing(
        input_per_million=1.32, cached_input_per_million=0.044, output_per_million=3.96
    ),
}


# on crée le client llm deepseek selon la config
def creer_client_llm(settings: Settings | None = None) -> LLMClient:
    settings = settings or lire_config()
    provider_name = settings.llm_provider.lower().strip()

    if provider_name != "deepseek":
        raise LLMConfigurationError(
            f"Fournisseur LLM inconnu : '{provider_name}'. Disponible : deepseek."
        )

    # la clé api vient du fichier .env
    api_key = settings.deepseek_api_key
    if api_key is None or not api_key.get_secret_value().strip():
        raise LLMConfigurationError("Clé API manquante : définissez DEEPSEEK_API_KEY dans .env.")

    # si aucun modèle n'est donné on prend celui par défaut
    model = settings.llm_model.strip()
    if not model:
        model = DEEPSEEK_MODELE_PAR_DEFAUT

    return OpenAICompatibleClient(
        provider_name=provider_name,
        base_url=DEEPSEEK_URL,
        api_key=api_key.get_secret_value().strip(),
        model=model,
        capabilities=ModelCapabilities(tool_calling=True, json_mode=True),
        pricing=PRIX_DEEPSEEK.get(model),
        # on désactive le mode réflexion de deepseek
        extra_body={"thinking": {"type": "disabled"}},
        timeout_seconds=settings.llm_timeout_seconds,
    )
