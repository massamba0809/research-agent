from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from research_agent.config import lire_config
from research_agent.core.exceptions import DatabaseConnectionError

# moteur et fabrique de sessions, créés une seule fois
_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


# crée le moteur de la base s'il n'existe pas encore
def obtenir_engine() -> AsyncEngine:
    global _engine, _session_factory
    if _engine is None:
        _engine = create_async_engine(lire_config().database_url, pool_pre_ping=True)
        _session_factory = async_sessionmaker(_engine, expire_on_commit=False)
    return _engine


# ouvre une session et valide à la fin
@asynccontextmanager
async def ouvrir_session() -> AsyncIterator[AsyncSession]:
    obtenir_engine()
    assert _session_factory is not None
    async with _session_factory() as session:
        try:
            yield session
            await session.commit()
        # en cas d'erreur on annule tout
        except Exception:
            await session.rollback()
            raise


# teste la connexion et renvoie la version de postgres
async def verifier_connexion() -> str:
    try:
        async with obtenir_engine().connect() as connection:
            result = await connection.execute(text("SELECT version()"))
            return result.scalar_one()
    except Exception as error:
        raise DatabaseConnectionError(
            f"Impossible de joindre PostgreSQL : {error}. "
            "La base est-elle démarrée ? (brew services start postgresql@15)"
        ) from error


# ferme les connexions à la base
async def fermer_connexions() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
    _engine = None
    _session_factory = None
