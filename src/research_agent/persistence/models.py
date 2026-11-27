import uuid
from datetime import datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

from research_agent.core.state import FetchStatus, MissionStatus, StepStatus


# écrit une contrainte sql pour n'accepter que les valeurs de l'enum
def _check_in(column: str, enum_class) -> str:
    values = ", ".join(f"'{member.value}'" for member in enum_class)
    return f"{column} IN ({values})"


# classe de base pour toutes les tables
class Base(DeclarativeBase):
    pass


# table des missions
class Task(Base):
    __tablename__ = "tasks"
    __table_args__ = (
        CheckConstraint(_check_in("status", MissionStatus), name="ck_tasks_status"),
        CheckConstraint("iterations_used >= 0 AND searches_used >= 0 AND tokens_used >= 0",
                        name="ck_tasks_counters_positive"),
    )

    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    objective: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default=MissionStatus.PENDING, nullable=False)

    # compteurs pour le budget de la mission
    iterations_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    searches_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    tokens_used: Mapped[int] = mapped_column(Integer, default=0, nullable=False)

    limits: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)

    tool_calls: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    usage: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    cost_usd: Mapped[float | None] = mapped_column(Float)
    elapsed_seconds: Mapped[float] = mapped_column(Float, default=0, nullable=False)
    search_queries: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    evaluations_done: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    evaluation_gaps: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)

    final_answer: Mapped[str | None] = mapped_column(Text)
    report_path: Mapped[str | None] = mapped_column(Text)
    error_message: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )

    # liens vers les plans, les événements et les sources
    plans: Mapped[list["Plan"]] = relationship(back_populates="task", cascade="all, delete-orphan")
    events: Mapped[list["Event"]] = relationship(back_populates="task", cascade="all, delete-orphan")
    sources: Mapped[list["Source"]] = relationship(back_populates="task", cascade="all, delete-orphan")


# table des plans, une mission peut avoir plusieurs versions
class Plan(Base):
    __tablename__ = "plans"
    __table_args__ = (UniqueConstraint("task_id", "version", name="uq_plans_task_version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False)
    version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    task: Mapped[Task] = relationship(back_populates="plans")
    steps: Mapped[list["Step"]] = relationship(
        back_populates="plan", cascade="all, delete-orphan", order_by="Step.position"
    )


# table des étapes d'un plan
class Step(Base):
    __tablename__ = "steps"
    __table_args__ = (
        UniqueConstraint("plan_id", "step_key", name="uq_steps_plan_key"),
        CheckConstraint(_check_in("status", StepStatus), name="ck_steps_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    plan_id: Mapped[int] = mapped_column(ForeignKey("plans.id", ondelete="CASCADE"), nullable=False)
    step_key: Mapped[str] = mapped_column(String(20), nullable=False)
    position: Mapped[int] = mapped_column(Integer, nullable=False)
    description: Mapped[str] = mapped_column(Text, nullable=False)
    expected_result: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(String(20), default=StepStatus.PENDING, nullable=False)
    depends_on: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)
    result_summary: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    added_by_evaluation: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)

    plan: Mapped[Plan] = relationship(back_populates="steps")


# table des événements, comme un journal de la mission
class Event(Base):
    __tablename__ = "events"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    step_id: Mapped[int | None] = mapped_column(ForeignKey("steps.id", ondelete="SET NULL"))
    event_type: Mapped[str] = mapped_column(String(50), nullable=False)
    payload: Mapped[dict] = mapped_column(JSONB, default=dict, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    task: Mapped[Task] = relationship(back_populates="events")


# table des sources trouvées sur le web
class Source(Base):
    __tablename__ = "sources"
    __table_args__ = (
        UniqueConstraint("task_id", "normalized_url", name="uq_sources_task_normalized_url"),
        UniqueConstraint("task_id", "source_key", name="uq_sources_task_key"),
        CheckConstraint(_check_in("fetch_status", FetchStatus), name="ck_sources_fetch_status"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False)
    source_key: Mapped[str] = mapped_column(String(10), nullable=False)
    url: Mapped[str] = mapped_column(Text, nullable=False)
    normalized_url: Mapped[str] = mapped_column(Text, nullable=False)
    final_url: Mapped[str | None] = mapped_column(Text)
    domain: Mapped[str] = mapped_column(String(255), nullable=False)
    title: Mapped[str | None] = mapped_column(Text)
    origin: Mapped[str] = mapped_column(String(10), default="search", nullable=False)
    search_snippet: Mapped[str | None] = mapped_column(Text)
    found_by_step: Mapped[str | None] = mapped_column(String(20))
    char_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    suspicious_passages: Mapped[list] = mapped_column(JSONB, default=list, nullable=False)
    fetch_status: Mapped[str] = mapped_column(String(20), default=FetchStatus.PENDING, nullable=False)
    http_status: Mapped[int | None] = mapped_column(Integer)
    error_message: Mapped[str | None] = mapped_column(Text)
    excerpt: Mapped[str | None] = mapped_column(Text)
    content_hash: Mapped[str | None] = mapped_column(String(64))
    fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    task: Mapped[Task] = relationship(back_populates="sources")
    evidence: Mapped[list["Evidence"]] = relationship(back_populates="source", cascade="all, delete-orphan")


# table des preuves avec leur citation
class Evidence(Base):
    __tablename__ = "evidence"
    __table_args__ = (UniqueConstraint("task_id", "evidence_key", name="uq_evidence_task_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    source_id: Mapped[int] = mapped_column(ForeignKey("sources.id", ondelete="CASCADE"), nullable=False)
    step_id: Mapped[int | None] = mapped_column(ForeignKey("steps.id", ondelete="SET NULL"))
    evidence_key: Mapped[str] = mapped_column(String(10), nullable=False)
    claim: Mapped[str] = mapped_column(Text, nullable=False)
    quote: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    source: Mapped[Source] = relationship(back_populates="evidence")


# table des fichiers produits, comme le rapport
class Artifact(Base):
    __tablename__ = "artifacts"

    id: Mapped[int] = mapped_column(primary_key=True)
    task_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("tasks.id", ondelete="CASCADE"), nullable=False, index=True
    )
    kind: Mapped[str] = mapped_column(String(30), nullable=False)
    path: Mapped[str] = mapped_column(Text, nullable=False)
    sha256: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
