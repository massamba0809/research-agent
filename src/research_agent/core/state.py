from enum import StrEnum

from research_agent.core.exceptions import InvalidTransitionError


# les statuts possibles d'une mission
class MissionStatus(StrEnum):
    PENDING = "PENDING"
    PLANNING = "PLANNING"
    RUNNING = "RUNNING"
    EVALUATING = "EVALUATING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"
    PAUSED = "PAUSED"


# les statuts possibles d'une étape du plan
class StepStatus(StrEnum):
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    DONE = "DONE"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"


# le résultat quand on télécharge une page
class FetchStatus(StrEnum):
    PENDING = "PENDING"
    OK = "OK"
    FAILED = "FAILED"
    BLOCKED = "BLOCKED"


# pour chaque statut, les statuts où on a le droit d'aller
TRANSITIONS_AUTORISEES: dict[MissionStatus, set[MissionStatus]] = {
    MissionStatus.PENDING: {MissionStatus.PLANNING, MissionStatus.RUNNING, MissionStatus.CANCELLED},
    MissionStatus.PLANNING: {MissionStatus.RUNNING, MissionStatus.FAILED,
                             MissionStatus.CANCELLED, MissionStatus.PAUSED},
    MissionStatus.RUNNING: {MissionStatus.EVALUATING, MissionStatus.COMPLETED, MissionStatus.FAILED,
                            MissionStatus.CANCELLED, MissionStatus.PAUSED},
    MissionStatus.EVALUATING: {MissionStatus.RUNNING, MissionStatus.COMPLETED, MissionStatus.FAILED,
                               MissionStatus.CANCELLED, MissionStatus.PAUSED},
    MissionStatus.PAUSED: {MissionStatus.RUNNING, MissionStatus.PLANNING,
                           MissionStatus.CANCELLED, MissionStatus.FAILED},
    # une mission finie ne peut plus changer de statut
    MissionStatus.COMPLETED: set(),
    MissionStatus.FAILED: set(),
    MissionStatus.CANCELLED: set(),
}

# quand la mission a un de ces statuts elle est finie
STATUTS_TERMINAUX = {MissionStatus.COMPLETED, MissionStatus.FAILED, MissionStatus.CANCELLED}


# vérifie qu'on a le droit de passer d'un statut à l'autre
def valider_transition(current: MissionStatus, new: MissionStatus) -> MissionStatus:
    if new not in TRANSITIONS_AUTORISEES[current]:
        raise InvalidTransitionError(f"Transition interdite : {current} → {new}")
    return new
