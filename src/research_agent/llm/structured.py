import json
import re

from pydantic import BaseModel, ValidationError

from research_agent.core.exceptions import LLMResponseError
from research_agent.llm.base import LLMClient, Message, TokenUsage

# pour enlever les balises ```json autour de la réponse
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


# on demande au modèle de suivre le schéma json
def construire_consigne_schema(output_model: type[BaseModel]) -> str:
    schema = json.dumps(output_model.model_json_schema(), ensure_ascii=False)
    return (
        "Réponds UNIQUEMENT avec un objet JSON valide, sans texte autour, "
        f"qui respecte exactement ce JSON Schema :\n{schema}"
    )


# on récupère juste le json dans le texte
def extraire_texte_json(content: str | None) -> str:
    text = (content or "").strip()
    match = _CODE_FENCE.search(text)
    if match:
        text = match.group(1).strip()
    return text


# on demande une réponse json et on la valide
async def generer_reponse_structuree(
    client: LLMClient,
    messages: list[Message],
    output_model: type[BaseModel],
    max_attempts: int = 2,
) -> tuple[BaseModel, TokenUsage]:
    conversation = [Message(role="system", content=construire_consigne_schema(output_model))]
    conversation += messages
    total_usage = TokenUsage()
    last_error = ""

    # si la réponse est invalide on redonne une chance
    for _ in range(max_attempts):
        response = await client.chat(conversation, json_mode=client.capabilities.json_mode)
        total_usage = total_usage.ajouter(response.usage)
        json_text = extraire_texte_json(response.content)

        if not json_text:
            last_error = "la réponse était vide"
        else:
            try:
                return output_model.model_validate_json(json_text), total_usage
            except ValidationError as error:
                last_error = str(error)

        # on renvoie l'erreur au modèle pour qu'il corrige
        conversation.append(Message(role="assistant", content=response.content or ""))
        conversation.append(
            Message(
                role="user",
                content=f"Ta réponse est invalide : {last_error}\n"
                "Renvoie uniquement le JSON corrigé.",
            )
        )

    raise LLMResponseError(
        f"Réponse structurée invalide après {max_attempts} essais : {last_error[:500]}"
    )
