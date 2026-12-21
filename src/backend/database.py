from os import getenv

from sqlalchemy import URL, create_engine
from sqlalchemy.orm import sessionmaker


def database_url() -> URL:
    return URL.create(
        "postgresql+psycopg",
        username=getenv("POSTGRES_USER", "pulmoguard"),
        password=getenv("POSTGRES_PASSWORD", "pulmoguard-local-dev"),
        host=getenv("POSTGRES_HOST", "127.0.0.1"),
        port=int(getenv("POSTGRES_PORT", "5432")),
        database=getenv("POSTGRES_DB", "pulmoguard"),
    )


engine = create_engine(database_url(), pool_pre_ping=True)
SessionFactory = sessionmaker(engine)
