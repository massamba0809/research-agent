import logging
from collections.abc import Callable
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


# tous les types d'événements que l'agent peut envoyer
class EventType(StrEnum):
    MISSION_STARTED = "mission_started"
    STATUS_CHANGED = "status_changed"
    PLAN_CREATED = "plan_created"
    TASK_STARTED = "task_started"
    TASK_FINISHED = "task_finished"
    ITERATION_STARTED = "iteration_started"
    LLM_RESPONSE = "llm_response"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    LIMIT_REACHED = "limit_reached"
    ERROR = "error"
    FINAL_ANSWER = "final_answer"
    EVALUATION_DONE = "evaluation_done"
    CONTEXT_COMPACTED = "context_compacted"
    REPORT_WRITTEN = "report_written"


# un événement avec son type, ses données et sa date
class AgentEvent(BaseModel):
    type: EventType
    payload: dict[str, Any] = Field(default_factory=dict)
    task_id: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


# un handler est une fonction qui reçoit un événement
EventHandler = Callable[[AgentEvent], None]


# envoie l'événement à tous les handlers
def emettre_evenement(
    handlers: list[EventHandler],
    event_type: EventType,
    payload: dict,
    task_id: str | None = None,
) -> None:
    event = AgentEvent(type=event_type, payload=payload, task_id=task_id)
    logger.debug("Événement %s : %s", event_type, payload)
    for handler in handlers:
        try:
            handler(event)
        # si un handler plante on continue avec les autres
        except Exception:
            logger.exception("Erreur dans un handler d'événements")
