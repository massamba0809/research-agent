import pytest
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from research_agent.core.state import MissionStatus
from research_agent.persistence.database import verifier_connexion, fermer_connexions, ouvrir_session
from research_agent.persistence.models import Evidence, Plan, Source, Step, Task

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
async def _close_engine():
    yield
    await fermer_connexions()


async def test_connection_returns_postgres_version():
    version = await verifier_connexion()
    assert "PostgreSQL" in version


async def test_create_mission_with_plan_source_and_evidence():
    async with ouvrir_session() as session:
        task = Task(objective="Comparer RAG et GraphRAG")
        plan = Plan(task=task, version=1)
        step = Step(plan=plan, step_key="t1", position=1,
                    description="Définir RAG", expected_result="Définition sourcée")
        source = Source(task=task, source_key="S1", url="https://example.org/rag",
                        normalized_url="https://example.org/rag", domain="example.org")
        session.add_all([task, plan, step, source])
        await session.flush()
        session.add(Evidence(task_id=task.id, source_id=source.id, step_id=step.id, evidence_key="E1",
                             claim="RAG combine recherche et génération", quote="..."))
        task_id = task.id

    async with ouvrir_session() as session:
        saved = await session.get(Task, task_id)
        assert saved.status == MissionStatus.PENDING
        evidence = (await session.execute(select(Evidence).where(Evidence.task_id == task_id))).scalars().all()
        assert len(evidence) == 1
        await session.delete(saved)


async def test_duplicate_url_in_same_mission_is_rejected():
    async with ouvrir_session() as session:
        task = Task(objective="Test déduplication")
        session.add(task)
    task_id = task.id

    with pytest.raises(IntegrityError):
        async with ouvrir_session() as session:
            session.add(Source(task_id=task_id, source_key="S1", url="https://a.org",
                               normalized_url="https://a.org", domain="a.org"))
            session.add(Source(task_id=task_id, source_key="S2", url="https://A.org/",
                               normalized_url="https://a.org", domain="a.org"))

    async with ouvrir_session() as session:
        await session.delete(await session.get(Task, task_id))


async def test_invalid_status_is_rejected_by_database():
    with pytest.raises(IntegrityError):
        async with ouvrir_session() as session:
            session.add(Task(objective="Statut invalide", status="DANCING"))
