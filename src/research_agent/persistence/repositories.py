import hashlib
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

from sqlalchemy import String, cast, func, select

from research_agent.core.agent_loop import AgentLimits
from research_agent.core.events import AgentEvent
from research_agent.core.exceptions import MissionNotFoundError
from research_agent.core.orchestrator import MissionState
from research_agent.core.state import FetchStatus, MissionStatus
from research_agent.llm.base import TokenUsage
from research_agent.persistence.database import ouvrir_session
from research_agent.persistence.models import Artifact, Event, Evidence, Plan, Source, Step, Task
from research_agent.planning.plan import Plan as PlanModel
from research_agent.planning.task import PlanTask
from research_agent.research.engine import ResearchSession
from research_agent.research.evidence import EvidenceRecord, SourceRecord
from research_agent.tools.executor import ToolBudget

# dossier où on garde le texte des pages lues
ARTIFACTS_DIR = Path("artifacts")
EXCERPT_CHARS = 1_000
PAGE_TEXT_KIND = "page_text"


# tout ce qu'on recharge depuis la base pour une mission
@dataclass
class SavedMission:
    state: MissionState
    sources: list[SourceRecord] = field(default_factory=list)
    evidence: list[EvidenceRecord] = field(default_factory=list)
    page_texts: dict[str, str] = field(default_factory=dict)
    search_queries: dict[str, list[str]] = field(default_factory=dict)
    created_at: datetime | None = None
    updated_at: datetime | None = None
    report_path: str | None = None
    missing_artifacts: list[str] = field(default_factory=list)


# sauvegarde et recharge une mission dans la base
class MissionStore:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = artifacts_dir
        self.mission_id: uuid.UUID | None = None
        self._pending_events: list[AgentEvent] = []
        self._written_artifacts: set[str] = set()


    # crée la mission dans la base et garde son id
    async def creer_mission(self, state: MissionState) -> uuid.UUID:
        limits = {**asdict(state.limits), "max_iterations_per_task": state.max_iterations_per_task,
                  "max_evaluations": state.max_evaluations}
        async with ouvrir_session() as db:
            task = Task(objective=state.mission, status=state.status, limits=limits)
            db.add(task)
            await db.flush()
            self.mission_id = task.id
        return self.mission_id

    # on garde les événements en attente jusqu'à la prochaine sauvegarde
    def enregistrer_evenement(self, event: AgentEvent) -> None:
        self._pending_events.append(event)

    # met à jour la mission, le plan, les sources et les événements
    async def sauvegarder_etat(self, state: MissionState, research: ResearchSession | None) -> None:
        # on écrit tout en une seule transaction
        async with ouvrir_session() as db:
            task = await db.get(Task, self.mission_id)
            task.status = state.status
            task.iterations_used = state.iterations
            task.searches_used = state.budget.searches_used
            task.tokens_used = state.usage.total_tokens
            task.usage = state.usage.model_dump()
            task.tool_calls = state.tool_calls
            task.cost_usd = state.cost_usd
            task.elapsed_seconds = state.secondes_ecoulees()
            task.final_answer = state.final_answer
            task.error_message = state.error
            task.evaluations_done = state.evaluations_done
            task.report_path = state.report_path
            task.evaluation_gaps = state.evaluation_gaps
            if research is not None:
                task.search_queries = research.queries

            step_ids = await self._sauvegarder_plan(db, state)
            if research is not None:
                await self._sauvegarder_recherche(db, research, step_ids)
            for event in self._pending_events:
                db.add(Event(
                    task_id=self.mission_id,
                    step_id=step_ids.get(event.task_id),
                    event_type=event.type,
                    payload=event.model_dump(mode="json")["payload"],
                    created_at=event.created_at,
                ))
        self._pending_events.clear()

    # enregistre le plan et ses étapes
    async def _sauvegarder_plan(self, db, state: MissionState) -> dict[str, int]:
        if state.plan is None:
            return {}
        plan_row = (await db.execute(select(Plan).where(Plan.task_id == self.mission_id))).scalar_one_or_none()
        if plan_row is None:
            plan_row = Plan(task_id=self.mission_id, version=1)
            db.add(plan_row)
            await db.flush()
        rows = (await db.execute(select(Step).where(Step.plan_id == plan_row.id))).scalars().all()
        steps_by_key = {row.step_key: row for row in rows}

        # on ajoute les étapes qui ne sont pas encore en base
        for position, plan_task in enumerate(state.plan.tasks, start=1):
            if plan_task.id not in steps_by_key:
                row = Step(plan_id=plan_row.id, step_key=plan_task.id, position=position,
                           description=plan_task.description,
                           expected_result=plan_task.expected_result,
                           depends_on=plan_task.depends_on,
                           added_by_evaluation=plan_task.added_by_evaluation)
                db.add(row)
                steps_by_key[plan_task.id] = row
        await db.flush()

        # puis on met à jour le statut de chaque étape
        for plan_task in state.plan.tasks:
            row = steps_by_key[plan_task.id]
            row.status = plan_task.status
            row.result_summary = plan_task.result
            row.error = plan_task.error
        return {key: row.id for key, row in steps_by_key.items()}

    # enregistre les sources et les preuves de la recherche
    async def _sauvegarder_recherche(self, db, research: ResearchSession, step_ids: dict[str, int]) -> None:
        existing = (await db.execute(select(Source).where(Source.task_id == self.mission_id))).scalars().all()
        rows_by_key = {row.source_key: row for row in existing}

        for record in research.sources.values():
            row = rows_by_key.get(record.id)
            if row is None:
                row = Source(task_id=self.mission_id, source_key=record.id)
                db.add(row)
                rows_by_key[record.id] = row
            row.url, row.normalized_url, row.final_url = record.url, record.normalized_url, record.final_url
            row.domain, row.title, row.origin = record.domain, record.title, record.origin
            row.search_snippet, row.found_by_step = record.search_snippet, record.found_by_task
            row.fetch_status, row.http_status = record.fetch_status, record.http_status
            row.error_message, row.fetched_at = record.error, record.retrieved_at
            row.char_count, row.content_hash = record.char_count, record.content_hash
            row.suspicious_passages = record.suspicious_passages

            # le texte complet de la page va dans un fichier à part
            text = research.page_texts.get(record.id)
            if text is not None:
                row.excerpt = text[:EXCERPT_CHARS]
                if record.id not in self._written_artifacts:
                    db.add(self._ecrire_texte_page(record.id, text))
        await db.flush()

        # on ajoute seulement les preuves pas encore enregistrées
        saved_keys = set((await db.execute(
            select(Evidence.evidence_key).where(Evidence.task_id == self.mission_id))).scalars())
        for evidence in research.evidence:
            if evidence.id in saved_keys:
                continue
            db.add(Evidence(task_id=self.mission_id, evidence_key=evidence.id,
                            source_id=rows_by_key[evidence.source_id].id,
                            step_id=step_ids.get(evidence.task_id),
                            claim=evidence.claim, quote=evidence.quote,
                            created_at=evidence.created_at))

    # écrit le texte d'une page dans un fichier
    def _ecrire_texte_page(self, source_key: str, text: str) -> Artifact:
        directory = self.artifacts_dir / str(self.mission_id)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{source_key}.txt"
        path.write_text(text, encoding="utf-8")
        self._written_artifacts.add(source_key)
        return Artifact(task_id=self.mission_id, kind=PAGE_TEXT_KIND, path=str(path),
                        sha256=hashlib.sha256(text.encode()).hexdigest())


    # recharge une mission complète depuis la base
    async def charger_mission(self, mission_id: uuid.UUID) -> SavedMission:
        task, steps, source_rows, evidence_rows, artifact_rows = await _lire_lignes_mission(mission_id)

        step_key_by_id = {step.id: step.step_key for step in steps}
        source_key_by_id = {row.id: row.source_key for row in source_rows}
        evidence = []
        for row in evidence_rows:
            evidence.append(EvidenceRecord(
                id=row.evidence_key, source_id=source_key_by_id[row.source_id],
                task_id=step_key_by_id.get(row.step_id), claim=row.claim,
                quote=row.quote, created_at=row.created_at))

        saved = SavedMission(
            state=_etat_depuis_base(task, steps),
            sources=[_source_depuis_base(row) for row in source_rows],
            evidence=evidence,
            search_queries=dict(task.search_queries or {}),
            created_at=task.created_at, updated_at=task.updated_at, report_path=task.report_path,
        )
        self._relire_textes_pages(saved, artifact_rows)
        self.mission_id = mission_id
        return saved

    # relit les fichiers texte des pages
    def _relire_textes_pages(self, saved: SavedMission, artifact_rows: list[Artifact]) -> None:
        for artifact in artifact_rows:
            path = Path(artifact.path)
            source_key = path.stem
            text = path.read_text(encoding="utf-8") if path.exists() else None
            # si le fichier manque ou a changé on le note
            if text is None or hashlib.sha256(text.encode()).hexdigest() != artifact.sha256:
                saved.missing_artifacts.append(source_key)
                continue
            saved.page_texts[source_key] = text
            self._written_artifacts.add(source_key)


# lit toutes les lignes d'une mission dans la base
async def _lire_lignes_mission(mission_id: uuid.UUID):
    async with ouvrir_session() as db:
        task = await db.get(Task, mission_id)
        if task is None:
            raise MissionNotFoundError(f"Mission introuvable : {mission_id}")
        plan_row = (await db.execute(select(Plan).where(Plan.task_id == mission_id))).scalar_one_or_none()
        steps = []
        if plan_row is not None:
            steps = (await db.execute(select(Step).where(Step.plan_id == plan_row.id)
                                      .order_by(Step.position))).scalars().all()
        source_rows = (await db.execute(select(Source).where(Source.task_id == mission_id)
                                        .order_by(Source.id))).scalars().all()
        evidence_rows = (await db.execute(select(Evidence).where(Evidence.task_id == mission_id)
                                          .order_by(Evidence.id))).scalars().all()
        artifact_rows = (await db.execute(select(Artifact).where(
            Artifact.task_id == mission_id, Artifact.kind == PAGE_TEXT_KIND))).scalars().all()
    return task, steps, source_rows, evidence_rows, artifact_rows


# reconstruit l'état de la mission à partir de la base
def _etat_depuis_base(task: Task, steps: list[Step]) -> MissionState:
    limits_data = dict(task.limits or {})
    per_task = limits_data.pop("max_iterations_per_task", 8)
    max_evaluations = limits_data.pop("max_evaluations", 0)
    limits = AgentLimits(**limits_data)
    plan = None
    if steps:
        plan = PlanModel(mission=task.objective, tasks=[
            PlanTask(id=s.step_key, description=s.description, expected_result=s.expected_result,
                     depends_on=list(s.depends_on), status=s.status, result=s.result_summary,
                     error=s.error, added_by_evaluation=s.added_by_evaluation)
            for s in steps
        ])
    return MissionState(
        mission=task.objective,
        limits=limits,
        budget=ToolBudget(max_searches=limits.max_searches, searches_used=task.searches_used),
        max_iterations_per_task=per_task,
        max_evaluations=max_evaluations,
        evaluations_done=task.evaluations_done,
        evaluation_gaps=list(task.evaluation_gaps or []),
        status=MissionStatus(task.status),
        plan=plan,
        iterations=task.iterations_used,
        tool_calls=task.tool_calls,
        usage=TokenUsage(**(task.usage or {})),
        final_answer=task.final_answer,
        error=task.error_message,
        cost_usd=task.cost_usd,
        mission_id=task.id,
        report_path=task.report_path,
        elapsed_before=task.elapsed_seconds,
    )


# transforme une ligne de la table sources en SourceRecord
def _source_depuis_base(row: Source) -> SourceRecord:
    return SourceRecord(
        id=row.source_key, url=row.url, normalized_url=row.normalized_url, domain=row.domain,
        title=row.title, origin=row.origin, search_snippet=row.search_snippet,
        fetch_status=FetchStatus(row.fetch_status), http_status=row.http_status,
        final_url=row.final_url, error=row.error_message, retrieved_at=row.fetched_at,
        char_count=row.char_count, content_hash=row.content_hash,
        suspicious_passages=list(row.suspicious_passages or []), found_by_task=row.found_by_step,
    )


# résumé d'une mission pour la liste
@dataclass
class MissionSummary:
    id: uuid.UUID
    objective: str
    status: str
    created_at: datetime
    steps_done: int
    steps_total: int
    cost_usd: float | None


# liste les dernières missions avec leur avancement
async def lister_missions(limit: int = 20) -> list[MissionSummary]:
    async with ouvrir_session() as db:
        tasks = (await db.execute(select(Task).order_by(Task.created_at.desc()).limit(limit))).scalars().all()
        # on compte les étapes par statut pour chaque mission
        counts = (await db.execute(
            select(Plan.task_id, Step.status, func.count())
            .join(Step, Step.plan_id == Plan.id)
            .where(Plan.task_id.in_([t.id for t in tasks]))
            .group_by(Plan.task_id, Step.status)
        )).all()
    done: dict[uuid.UUID, int] = {}
    total: dict[uuid.UUID, int] = {}
    for task_id, status, count in counts:
        total[task_id] = total.get(task_id, 0) + count
        if status == "DONE":
            done[task_id] = done.get(task_id, 0) + count
    return [MissionSummary(id=t.id, objective=t.objective, status=t.status, created_at=t.created_at,
                           steps_done=done.get(t.id, 0), steps_total=total.get(t.id, 0),
                           cost_usd=t.cost_usd)
            for t in tasks]


# début d'un uuid, au moins 4 caractères
_ID_PREFIX = re.compile(r"^[0-9a-f-]{4,36}$")


# retrouve une mission à partir du début de son id
async def trouver_id_mission(prefix: str) -> uuid.UUID:
    prefix = prefix.strip().lower()
    if not _ID_PREFIX.match(prefix):
        raise MissionNotFoundError(f"Identifiant invalide : '{prefix}' (au moins 4 caractères hexadécimaux).")
    async with ouvrir_session() as db:
        matches = (await db.execute(
            select(Task.id).where(cast(Task.id, String).like(f"{prefix}%")).limit(2))).scalars().all()
    if not matches:
        raise MissionNotFoundError(f"Aucune mission ne commence par '{prefix}'.")
    if len(matches) > 1:
        raise MissionNotFoundError(f"Plusieurs missions commencent par '{prefix}' : précisez.")
    return matches[0]


# les derniers événements d'une mission, du plus ancien au plus récent
async def charger_evenements(mission_id: uuid.UUID, limit: int = 30) -> list[Event]:
    async with ouvrir_session() as db:
        rows = (await db.execute(select(Event).where(Event.task_id == mission_id)
                                 .order_by(Event.id.desc()).limit(limit))).scalars().all()
    return list(reversed(rows))


# enregistre le chemin du rapport dans la mission
async def enregistrer_chemin_rapport(mission_id: uuid.UUID, chemin: str) -> None:
    async with ouvrir_session() as db:
        task = await db.get(Task, mission_id)
        if task is None:
            raise MissionNotFoundError(f"Mission introuvable : {mission_id}")
        task.report_path = chemin
