from pydantic import BaseModel, Field, model_validator

from research_agent.core.state import StepStatus
from research_agent.planning.task import PlanTask, PlanTaskDraft, ProposedTask

# nombre maximum d'étapes dans un plan
MAX_TACHES = 8


# vérifie les doublons, les dépendances inconnues et les cycles
def trouver_probleme_dependances(tasks: list[PlanTaskDraft]) -> str | None:
    probleme = chercher_doublons(tasks)
    if probleme is not None:
        return probleme

    probleme = chercher_dependances_inconnues(tasks)
    if probleme is not None:
        return probleme

    probleme = chercher_cycle(tasks)
    return probleme


# cherche les ids qui apparaissent plusieurs fois
def chercher_doublons(tasks: list[PlanTaskDraft]) -> str | None:
    deja_vus = []
    doublons = []
    for task in tasks:
        if task.id in deja_vus:
            if task.id not in doublons:
                doublons.append(task.id)
        else:
            deja_vus.append(task.id)

    if len(doublons) > 0:
        doublons.sort()
        return f"identifiants en double : {doublons}"
    return None


# cherche les dépendances vers des étapes qui n'existent pas
def chercher_dependances_inconnues(tasks: list[PlanTaskDraft]) -> str | None:
    ids_existants = []
    for task in tasks:
        ids_existants.append(task.id)

    for task in tasks:
        # une tâche ne peut pas dépendre d'elle-même
        if task.id in task.depends_on:
            return f"la tâche {task.id} dépend d'elle-même"

        inconnues = []
        for dependance in task.depends_on:
            if dependance not in ids_existants:
                inconnues.append(dependance)
        if len(inconnues) > 0:
            inconnues.sort()
            return f"la tâche {task.id} dépend d'étapes inexistantes : {inconnues}"
    return None


# cherche si des étapes dépendent les unes des autres en boucle
def chercher_cycle(tasks: list[PlanTaskDraft]) -> str | None:
    terminees = []
    restantes = list(tasks)

    # à chaque tour on enlève les tâches qui sont prêtes
    while len(restantes) > 0:
        pretes = []
        for task in restantes:
            toutes_les_dependances_terminees = True
            for dependance in task.depends_on:
                if dependance not in terminees:
                    toutes_les_dependances_terminees = False
            if toutes_les_dependances_terminees:
                pretes.append(task)

        # plus rien n'avance donc il y a un cycle
        if len(pretes) == 0:
            ids_bloques = []
            for task in restantes:
                ids_bloques.append(task.id)
            ids_bloques.sort()
            return f"dépendances circulaires entre : {ids_bloques}"

        for task in pretes:
            terminees.append(task.id)
        nouvelles_restantes = []
        for task in restantes:
            if task.id not in terminees:
                nouvelles_restantes.append(task)
        restantes = nouvelles_restantes

    return None


# le plan brouillon renvoyé par le LLM
class PlanDraft(BaseModel):
    tasks: list[PlanTaskDraft] = Field(min_length=1, max_length=MAX_TACHES)

    # pydantic vérifie le plan juste après sa création
    @model_validator(mode="after")
    def verifier_dependances(self) -> "PlanDraft":
        problem = trouver_probleme_dependances(self.tasks)
        if problem:
            raise ValueError(f"Plan invalide : {problem}")
        return self


# le vrai plan avec la mission et ses étapes
class Plan(BaseModel):
    mission: str
    tasks: list[PlanTask]

    @model_validator(mode="after")
    def verifier_dependances(self) -> "Plan":
        problem = trouver_probleme_dependances(self.tasks)
        if problem:
            raise ValueError(f"Plan invalide : {problem}")
        return self

    # crée un plan à partir du brouillon du LLM
    @classmethod
    def depuis_brouillon(cls, mission: str, draft: PlanDraft) -> "Plan":
        taches = []
        for brouillon in draft.tasks:
            tache = PlanTask(id=brouillon.id, description=brouillon.description,
                             expected_result=brouillon.expected_result,
                             depends_on=brouillon.depends_on)
            taches.append(tache)
        return cls(mission=mission, tasks=taches)

    # on cherche la tâche avec cet id
    def trouver_tache(self, task_id: str) -> PlanTask:
        for task in self.tasks:
            if task.id == task_id:
                return task
        raise ValueError(f"Aucune tâche {task_id} dans le plan")

    # compte les tâches qui ont ce statut
    def compter(self, status: StepStatus) -> int:
        nombre = 0
        for task in self.tasks:
            if task.status == status:
                nombre = nombre + 1
        return nombre


# renvoie la prochaine tâche qu'on peut lancer
def prochaine_tache(plan: Plan) -> PlanTask | None:
    sauter_taches_bloquees(plan)
    for task in plan.tasks:
        if task.status != StepStatus.PENDING:
            continue
        if dependances_terminees(plan, task):
            return task
    return None


# vérifie que toutes les dépendances sont finies
def dependances_terminees(plan: Plan, task: PlanTask) -> bool:
    for dependance_id in task.depends_on:
        dependance = plan.trouver_tache(dependance_id)
        if dependance.status != StepStatus.DONE:
            return False
    return True


# saute les tâches dont une dépendance a échoué
def sauter_taches_bloquees(plan: Plan) -> None:
    # on recommence tant que ça change quelque chose
    il_y_a_eu_un_changement = True
    while il_y_a_eu_un_changement:
        il_y_a_eu_un_changement = False
        for task in plan.tasks:
            if task.status != StepStatus.PENDING:
                continue

            bloquantes = []
            for dependance_id in task.depends_on:
                dependance = plan.trouver_tache(dependance_id)
                if dependance.status == StepStatus.FAILED or dependance.status == StepStatus.SKIPPED:
                    bloquantes.append(dependance_id)

            if len(bloquantes) > 0:
                task.status = StepStatus.SKIPPED
                task.error = f"dépendance non terminée : {', '.join(bloquantes)}"
                il_y_a_eu_un_changement = True


# passe une tâche en cours
def demarrer_tache(task: PlanTask) -> None:
    _verifier_statut_tache(task, StepStatus.PENDING)
    task.status = StepStatus.RUNNING


# la tâche est finie, on garde son résultat
def terminer_tache(task: PlanTask, result: str) -> None:
    _verifier_statut_tache(task, StepStatus.RUNNING)
    task.status = StepStatus.DONE
    task.result = result


# la tâche a échoué, on garde l'erreur
def marquer_tache_echouee(task: PlanTask, error: str) -> None:
    _verifier_statut_tache(task, StepStatus.RUNNING)
    task.status = StepStatus.FAILED
    task.error = error


# on saute toutes les tâches qui n'ont pas commencé
def sauter_taches_restantes(plan: Plan, reason: str) -> None:
    for task in plan.tasks:
        if task.status == StepStatus.PENDING:
            task.status = StepStatus.SKIPPED
            task.error = reason


# les tâches coupées en plein milieu repartent en attente
def remettre_taches_en_attente(plan: Plan) -> list[str]:
    reset = []
    for task in plan.tasks:
        if task.status == StepStatus.RUNNING:
            task.status = StepStatus.PENDING
            reset.append(task.id)
    return reset


# ajoute les étapes proposées par l'évaluateur
def ajouter_taches(plan: Plan, nouvelles_taches: list[ProposedTask]) -> list[PlanTask]:
    ajoutees = []
    for brouillon in nouvelles_taches:
        numero = prochain_numero_tache(plan)

        # on garde seulement les dépendances déjà terminées
        dependances = []
        for dependance_id in brouillon.depends_on:
            if est_une_tache_terminee(plan, dependance_id):
                dependances.append(dependance_id)

        task = PlanTask(id=f"t{numero}", description=brouillon.description,
                        expected_result=brouillon.expected_result, depends_on=dependances,
                        added_by_evaluation=True)
        plan.tasks.append(task)
        ajoutees.append(task)
    return ajoutees


def est_une_tache_terminee(plan: Plan, task_id: str) -> bool:
    for task in plan.tasks:
        if task.id == task_id and task.status == StepStatus.DONE:
            return True
    return False


# cherche le plus grand numéro pour donner le suivant
def prochain_numero_tache(plan: Plan) -> int:
    plus_grand = 0
    for task in plan.tasks:
        numero = int(task.id[1:])
        if numero > plus_grand:
            plus_grand = numero
    return plus_grand + 1


# erreur si la tâche n'a pas le statut attendu
def _verifier_statut_tache(task: PlanTask, expected: StepStatus) -> None:
    if task.status != expected:
        raise ValueError(f"Tâche {task.id} : statut {task.status}, attendu {expected}")
