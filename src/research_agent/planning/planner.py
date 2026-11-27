from research_agent.llm.base import LLMClient, Message, TokenUsage
from research_agent.llm.structured import generer_reponse_structuree
from research_agent.planning.plan import MAX_TACHES, Plan, PlanDraft

# consigne donnée au LLM pour faire le plan
PLANNER_SYSTEM_PROMPT = f"""Tu es le planificateur d'un agent de recherche autonome.
Tu reçois une mission et tu la découpes en étapes de recherche exécutées une par une.

Règles :
- Entre 2 et {MAX_TACHES} étapes. Moins si la mission est simple.
- Chaque étape est concrète et réalisable par recherche d'informations ou calcul.
- `expected_result` décrit précisément ce que l'étape doit produire.
- `depends_on` liste uniquement des étapes PRÉCÉDENTES dont le résultat est nécessaire.
- N'ajoute PAS d'étape finale de synthèse ou de rédaction du rapport : le système la fait.
- Rédige les étapes dans la langue de la mission."""


# demande au LLM de découper la mission en étapes
async def creer_plan(mission: str, llm: LLMClient) -> tuple[Plan, TokenUsage]:
    draft, usage = await generer_reponse_structuree(
        llm,
        [
            Message(role="system", content=PLANNER_SYSTEM_PROMPT),
            Message(role="user", content=f"Mission : {mission}"),
        ],
        PlanDraft,
        max_attempts=3,
    )
    # on transforme le brouillon en vrai plan
    return Plan.depuis_brouillon(mission, draft), usage
