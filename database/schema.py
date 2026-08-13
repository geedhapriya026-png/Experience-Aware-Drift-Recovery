"""
SQLite schema definitions and migration helpers for the Landmark Memory Bank.
"""

from __future__ import annotations

SCHEMA_VERSION = 1

CREATE_LANDMARKS = """
CREATE TABLE IF NOT EXISTS landmarks (
    landmark_id     TEXT PRIMARY KEY,
    name            TEXT NOT NULL,
    category        TEXT NOT NULL DEFAULT 'Unknown',
    position_x      REAL NOT NULL,
    position_y      REAL NOT NULL,
    descriptor      BLOB,
    descriptor_length INTEGER NOT NULL DEFAULT 0,
    visibility_radius REAL NOT NULL DEFAULT 180.0,
    detection_radius  REAL NOT NULL DEFAULT 90.0,
    created_time    REAL NOT NULL,
    updated_time    REAL NOT NULL
);
"""

CREATE_RELIABILITY = """
CREATE TABLE IF NOT EXISTS reliability (
    landmark_id         TEXT PRIMARY KEY,
    reliability_score   REAL NOT NULL DEFAULT 0.5,
    confidence_score    REAL NOT NULL DEFAULT 0.5,
    trust_level         TEXT NOT NULL DEFAULT 'unknown',
    success_count       INTEGER NOT NULL DEFAULT 0,
    failure_count       INTEGER NOT NULL DEFAULT 0,
    recovery_attempts   INTEGER NOT NULL DEFAULT 0,
    success_rate        REAL NOT NULL DEFAULT 0.0,
    trend               TEXT NOT NULL DEFAULT 'stable',
    avg_recovery_time   REAL NOT NULL DEFAULT 0.0,
    avg_pose_error      REAL NOT NULL DEFAULT 0.0,
    avg_confidence_gain REAL NOT NULL DEFAULT 0.0,
    FOREIGN KEY (landmark_id) REFERENCES landmarks(landmark_id) ON DELETE CASCADE
);
"""

CREATE_RECOVERY_HISTORY = """
CREATE TABLE IF NOT EXISTS recovery_history (
    recovery_id         TEXT PRIMARY KEY,
    landmark_id         TEXT NOT NULL,
    recovery_time       REAL NOT NULL,
    recovery_duration   REAL NOT NULL DEFAULT 0.0,
    success             INTEGER NOT NULL DEFAULT 0,
    failure_reason      TEXT,
    confidence_before   REAL NOT NULL DEFAULT 0.0,
    confidence_after    REAL NOT NULL DEFAULT 0.0,
    pose_error_before   REAL NOT NULL DEFAULT 0.0,
    pose_error_after    REAL NOT NULL DEFAULT 0.0,
    timestamp           REAL NOT NULL,
    FOREIGN KEY (landmark_id) REFERENCES landmarks(landmark_id) ON DELETE CASCADE
);
"""

CREATE_LEARNING_HISTORY = """
CREATE TABLE IF NOT EXISTS learning_history (
    learning_id     TEXT PRIMARY KEY,
    landmark_id     TEXT NOT NULL,
    old_reliability REAL NOT NULL,
    new_reliability REAL NOT NULL,
    reason          TEXT,
    learning_rate   REAL NOT NULL DEFAULT 0.1,
    timestamp       REAL NOT NULL,
    FOREIGN KEY (landmark_id) REFERENCES landmarks(landmark_id) ON DELETE CASCADE
);
"""

CREATE_SIMULATION_RUNS = """
CREATE TABLE IF NOT EXISTS simulation_runs (
    run_id                  TEXT PRIMARY KEY,
    start_time              REAL NOT NULL,
    end_time                REAL,
    recoveries              INTEGER NOT NULL DEFAULT 0,
    successes               INTEGER NOT NULL DEFAULT 0,
    failures                INTEGER NOT NULL DEFAULT 0,
    average_recovery_time   REAL NOT NULL DEFAULT 0.0
);
"""

CREATE_META = """
CREATE TABLE IF NOT EXISTS meta (
    key     TEXT PRIMARY KEY,
    value   TEXT NOT NULL
);
"""

# Indexes for performance with 1000+ recovery records
INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_landmarks_category ON landmarks(category);",
    "CREATE INDEX IF NOT EXISTS idx_landmarks_position ON landmarks(position_x, position_y);",
    "CREATE INDEX IF NOT EXISTS idx_reliability_score ON reliability(reliability_score DESC);",
    "CREATE INDEX IF NOT EXISTS idx_reliability_success ON reliability(success_rate DESC);",
    "CREATE INDEX IF NOT EXISTS idx_recovery_landmark ON recovery_history(landmark_id);",
    "CREATE INDEX IF NOT EXISTS idx_recovery_timestamp ON recovery_history(timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_learning_landmark ON learning_history(landmark_id);",
    "CREATE INDEX IF NOT EXISTS idx_learning_timestamp ON learning_history(timestamp DESC);",
]

ALL_TABLES = [
    CREATE_META,
    CREATE_LANDMARKS,
    CREATE_RELIABILITY,
    CREATE_RECOVERY_HISTORY,
    CREATE_LEARNING_HISTORY,
    CREATE_SIMULATION_RUNS,
]
