from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)


def make_engine(url: str) -> AsyncEngine:
    # pool_pre_ping: drop connections Postgres closed (restart, idle timeout) instead of failing a request
    return create_async_engine(url, pool_pre_ping=True)


def make_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    # expire_on_commit=False: objects stay readable after commit, without a lazy reload
    # (lazy loads raise in async code)
    return async_sessionmaker(engine, expire_on_commit=False)
