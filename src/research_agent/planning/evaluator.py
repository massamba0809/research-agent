from pydantic import BaseModel, Field

from research_agent.llm.base import LLMClient, Message, TokenUsage
from research_agent.llm.structured import generer_reponse_structuree
from research_agent.memory.context_manager import construire_consigne_evaluation
from research_agent.planning.plan import Plan
from research_agent.planning.task import ProposedTask
from research_agent.research.engine import ResearchSession

# pas plus de 2 nouvelles étapes à chaque évaluation
MAX_TACHES_PAR_EVALUATION = 2

# consigne donnée au LLM pour juger la mission
EVALUATOR_SYSTEM_PROMPT = f"""Tu es l'évaluateur d'un agent de recherche autonome.
Tu reçois une mission, les résultats de ses étapes et les preuves vérifiées.
Ton rôle : dire si la mission est suffisamment couverte pour rédiger la réponse finale.

Règles :
- `is_sufficient` = true si les questions principales de la mission ont une réponse
  appuyée par des sources. Une couverture imparfaite mais honnête peut suffire.
- `gaps` : les lacunes IMPORTANTES seulement (question non traitée, étape échouée,
  affirmation clé sans preuve). Liste vide si rien d'important ne manque.
- `new_tasks` : au plus {MAX_TACHES_PAR_EVALUATION} étapes de recherche qui comblent ces lacunes.
  Chaque étape est concrète et ne refait PAS une étape déjà terminée.
  `depends_on` ne cite que des étapes TERMINÉES (ex. "t2").
  Liste vide si `is_sufficient` est true.
- Rédige dans la langue de la mission."""


# la réponse attendue de l'évaluateur
class EvaluationVerdict(BaseModel):
    is_sufficient: bool = Field(description="La mission est-elle assez couverte pour conclure ?")
    coverage_score: int = Field(ge=0, le=10, description="Couverture de la mission, de 0 à 10.")
    gaps: list[str] = Field(default_factory=list, max_length=5,
                            description="Lacunes importantes qui restent.")
    new_tasks: list[ProposedTask] = Field(default_factory=list, max_length=MAX_TACHES_PAR_EVALUATION,
                                          description="Étapes complémentaires proposées.")


# demande au LLM si la mission est assez couverte
async def evaluer_mission(
    plan: Plan,
    llm: LLMClient,
    research: ResearchSession | None = None,
    *,
    max_nouvelles_taches: int = MAX_TACHES_PAR_EVALUATION,
    iterations_restantes: int | None = None,
    recherches_restantes: int | None = None,
) -> tuple[EvaluationVerdict, TokenUsage]:
    consigne = construire_consigne_evaluation(
        plan, research,
        max_nouvelles_taches=max_nouvelles_taches,
        iterations_restantes=iterations_restantes,
        recherches_restantes=recherches_restantes,
    )
    verdict, usage = await generer_reponse_structuree(
        llm,
        [
            Message(role="system", content=EVALUATOR_SYSTEM_PROMPT),
            Message(role="user", content=consigne),
        ],
        EvaluationVerdict,
        max_attempts=2,
    )
    # on enlève les étapes en trop
    garder_taches_autorisees(verdict, max_nouvelles_taches)
    return verdict, usage


# si c'est suffisant on ne garde aucune nouvelle étape
def garder_taches_autorisees(verdict: EvaluationVerdict, max_nouvelles_taches: int) -> None:
    if verdict.is_sufficient:
        verdict.new_tasks = []
        return
    verdict.new_tasks = verdict.new_tasks[:max_nouvelles_taches]
