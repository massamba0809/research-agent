from pydantic import BaseModel, Field

from research_agent.core.state import StepStatus

# un id doit ressembler à t1, t2, t12
TASK_ID_PATTERN = r"^t[0-9]{1,2}$"


# une étape proposée par le LLM quand il fait le plan
class PlanTaskDraft(BaseModel):
    id: str = Field(pattern=TASK_ID_PATTERN, description="Identifiant court : t1, t2, t3...")
    description: str = Field(min_length=10, max_length=500,
                             description="Ce qu'il faut rechercher ou analyser, concrètement.")
    expected_result: str = Field(min_length=5, max_length=300,
                                 description="Ce que l'étape doit produire.")
    depends_on: list[str] = Field(default_factory=list,
                                  description="Identifiants des étapes à terminer avant celle-ci.")


# une étape en plus proposée par l'évaluateur
class ProposedTask(BaseModel):
    description: str = Field(min_length=10, max_length=500,
                             description="Ce qu'il faut rechercher pour combler la lacune.")
    expected_result: str = Field(min_length=5, max_length=300,
                                 description="Ce que l'étape doit produire.")
    depends_on: list[str] = Field(default_factory=list,
                                  description="Étapes TERMINÉES dont le résultat est utile (ex. t2).")


# une étape du plan avec son statut et son résultat
class PlanTask(PlanTaskDraft):
    status: StepStatus = StepStatus.PENDING
    result: str | None = None
    error: str | None = None
    added_by_evaluation: bool = False
