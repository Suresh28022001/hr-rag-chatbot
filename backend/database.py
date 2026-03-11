"""
database.py — MySQL models + async SQLAlchemy engine
Tables: users, documents, chat_sessions, chat_messages
"""

from __future__ import annotations
import os
from datetime import datetime

from sqlalchemy.ext.asyncio import (
    create_async_engine,
    AsyncSession,
    async_sessionmaker,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy import (
    String, Text, DateTime, Integer, Boolean,
    ForeignKey, Enum as SAEnum,
)
from dotenv import load_dotenv

load_dotenv()

MYSQL_HOST     = os.getenv("MYSQL_HOST", "localhost")
MYSQL_PORT     = os.getenv("MYSQL_PORT", "3306")
MYSQL_USER     = os.getenv("MYSQL_USER", "root")
MYSQL_PASSWORD = os.getenv("MYSQL_PASSWORD", "")
MYSQL_DATABASE = os.getenv("MYSQL_DATABASE", "hr_chatbot_v2")

DATABASE_URL = (
    f"mysql+aiomysql://{MYSQL_USER}:{MYSQL_PASSWORD}"
    f"@{MYSQL_HOST}:{MYSQL_PORT}/{MYSQL_DATABASE}"
)

engine = create_async_engine(DATABASE_URL, echo=False, pool_pre_ping=True, pool_recycle=3600)
AsyncSessionLocal = async_sessionmaker(bind=engine, class_=AsyncSession, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


# ── Users ─────────────────────────────────────────────────────────────────────
class User(Base):
    __tablename__ = "users"

    id:           Mapped[int]  = mapped_column(Integer, primary_key=True, autoincrement=True)
    username:     Mapped[str]  = mapped_column(String(80),  unique=True, nullable=False)
    email:        Mapped[str]  = mapped_column(String(255), unique=True, nullable=False)
    password_hash:Mapped[str]  = mapped_column(String(255), nullable=False)
    role:         Mapped[str]  = mapped_column(SAEnum("hr", "user", name="user_role"), nullable=False, default="user")
    is_active:    Mapped[bool] = mapped_column(Boolean, default=True)
    created_at:   Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    sessions: Mapped[list["ChatSession"]] = relationship("ChatSession", back_populates="user", cascade="all, delete-orphan")


# ── Documents ─────────────────────────────────────────────────────────────────
class Document(Base):
    __tablename__ = "documents"

    id:            Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_name: Mapped[str]      = mapped_column(String(255), nullable=False)
    file_type:     Mapped[str]      = mapped_column(String(20),  nullable=False)
    upload_date:   Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    chunk_count:   Mapped[int]      = mapped_column(Integer, default=0)
    uploaded_by:   Mapped[int]      = mapped_column(ForeignKey("users.id"), nullable=False)


# ── Chat Sessions ─────────────────────────────────────────────────────────────
class ChatSession(Base):
    __tablename__ = "chat_sessions"

    id:         Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id:    Mapped[int]      = mapped_column(ForeignKey("users.id"), nullable=False)
    title:      Mapped[str]      = mapped_column(String(255), nullable=False, default="New conversation")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    user:     Mapped["User"]              = relationship("User", back_populates="sessions")
    messages: Mapped[list["ChatMessage"]] = relationship("ChatMessage", back_populates="session", cascade="all, delete-orphan", order_by="ChatMessage.timestamp")


# ── Chat Messages ─────────────────────────────────────────────────────────────
class ChatMessage(Base):
    __tablename__ = "chat_messages"

    id:           Mapped[int]      = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id:   Mapped[int]      = mapped_column(ForeignKey("chat_sessions.id"), nullable=False)
    user_message: Mapped[str]      = mapped_column(Text, nullable=False)
    ai_response:  Mapped[str]      = mapped_column(Text, nullable=False)
    timestamp:    Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    session: Mapped["ChatSession"] = relationship("ChatSession", back_populates="messages")


# ── Helpers ───────────────────────────────────────────────────────────────────
async def init_db():
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    print("✅ Database tables initialized.")


async def get_db() -> AsyncSession:
    async with AsyncSessionLocal() as session:
        yield session
