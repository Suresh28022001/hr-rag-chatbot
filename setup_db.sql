-- ============================================================
-- setup_db.sql  –  HR RAG Chatbot MySQL Setup
-- Run once before starting the application:
--   mysql -u root -p < setup_db.sql
-- ============================================================

CREATE DATABASE IF NOT EXISTS hr_chatbot
  DEFAULT CHARACTER SET utf8mb4
  DEFAULT COLLATE utf8mb4_unicode_ci;

USE hr_chatbot;

-- ── documents table ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS documents (
  id            INT          NOT NULL AUTO_INCREMENT,
  document_name VARCHAR(255) NOT NULL,
  upload_date   DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  chunk_count   INT          NOT NULL DEFAULT 0,
  PRIMARY KEY (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- ── chat_history table ───────────────────────────────────────
CREATE TABLE IF NOT EXISTS chat_history (
  id           INT      NOT NULL AUTO_INCREMENT,
  user_message TEXT     NOT NULL,
  ai_response  TEXT     NOT NULL,
  timestamp    DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;

-- Verify
SHOW TABLES;
SELECT 'Database setup complete!' AS status;
