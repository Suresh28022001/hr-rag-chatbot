"""
database.py - MySQL database setup and models
Uses SQLAlchemy with aiomysql for async operations
"""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy import String, Text, DateTime, Integer
from datetime import datetime
import os
from dotenv import load_dotenv

load_dotenv()

# ── Database URL ────────────────────────────────────────────────────────────
MYSQL_HOST     = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT     = os.getenv("MYSQL_PORT", "3306")
MYSQL_USER     = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "hr_chatbot")

DATABASE_URL = (
    f"mysql+aiomysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
)

# ── Engine & Session ─────────────────────────────────────────────────────────
engine = create_async_engine(
    DATABASE_URL,
    echo=False,
    pool_pre_ping=True,
    pool_recycle=3600,
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
)


# ── Base Model ───────────────────────────────────────────────────────────────
class Base(DeclarativeBase):
    pass


# ── ORM Models ───────────────────────────────────────────────────────────────
class Document(Base):
    __tablename__ = "documents"

    id:            Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_name: Mapped[str]      = mapped_column(String(255), nullable=False)
    upload_date:   Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    chunk_count:   Mapped[int]      = mapped_column(Integer, default=0)


class ChatHistory(Base):
    __tablename__ = "chat_history"

    id:           Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_message: Mapped[str]      = mapped_column(Text, nullable=False)
    ai_response:  Mapped[str]      = mapped_column(Text, nullable=False)
    timestamp:    Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


# ── Init Tables ──────────────────────────────────────────────────────────────
async def init_db():
    """Create all tables if they don't exist."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✅ Database tables initialized.")


# ── Dependency ───────────────────────────────────────────────────────────────
async def get_db() -> AsyncSession:
    """FastAPI dependency: yields an async DB session."""
    async with AsyncSessionLocal() as session:
        yield session
