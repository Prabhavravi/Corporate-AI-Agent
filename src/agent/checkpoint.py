"""Small SQLite-backed LangGraph checkpointer for local-first workflows.

The implementation stores LangGraph's already-serialized checkpoint bytes in
SQLite; it does not deserialize database content until LangGraph requests it.
This keeps approval state and workflow checkpoints in the same local control
plane without adding an uncontrolled external service.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.base import (
    Checkpoint,
    CheckpointMetadata,
    ChannelVersions,
    RunnableConfig,
)


_ALLOWED_MODULES = [
    ("llm.schemas", "AgentPlan"),
    ("llm.schemas", "AgentResponse"),
    ("llm.schemas", "EvidenceContext"),
    ("llm.schemas", "EvidenceSufficiency"),
    ("llm.schemas", "IntentCategory"),
    ("llm.schemas", "IntentResult"),
    ("llm.schemas", "RiskLevel"),
    ("llm.schemas", "SourceCitation"),
    ("llm.schemas", "ToolCallRequest"),
]


class SQLiteCheckpointSaver(InMemorySaver):
    """Persist the standard LangGraph saver representation in SQLite."""

    def __init__(self, connection: sqlite3.Connection | str | Path) -> None:
        super().__init__(
            serde=JsonPlusSerializer(allowed_msgpack_modules=_ALLOWED_MODULES)
        )
        self._connection = (
            connection
            if isinstance(connection, sqlite3.Connection)
            else sqlite3.connect(str(connection), check_same_thread=False)
        )
        self._persist_lock = threading.RLock()
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS langgraph_checkpoints ("
            "thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL, checkpoint_id TEXT NOT NULL, "
            "checkpoint_type TEXT NOT NULL, checkpoint_bytes BLOB NOT NULL, "
            "metadata_type TEXT NOT NULL, metadata_bytes BLOB NOT NULL, parent_checkpoint_id TEXT, "
            "PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id))"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS langgraph_checkpoint_blobs ("
            "thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL, channel TEXT NOT NULL, "
            "version_type TEXT NOT NULL, version_value TEXT NOT NULL, value_type TEXT NOT NULL, "
            "value_bytes BLOB NOT NULL, PRIMARY KEY (thread_id, checkpoint_ns, channel, version_value))"
        )
        self._connection.execute(
            "CREATE TABLE IF NOT EXISTS langgraph_checkpoint_writes ("
            "thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL, checkpoint_id TEXT NOT NULL, "
            "task_id TEXT NOT NULL, write_index INTEGER NOT NULL, channel TEXT NOT NULL, "
            "value_type TEXT NOT NULL, value_bytes BLOB NOT NULL, task_path TEXT NOT NULL, "
            "PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, write_index))"
        )
        self._connection.commit()
        self._load()

    def _load(self) -> None:
        for row in self._connection.execute(
            "SELECT thread_id, checkpoint_ns, checkpoint_id, checkpoint_type, checkpoint_bytes, "
            "metadata_type, metadata_bytes, parent_checkpoint_id FROM langgraph_checkpoints"
        ):
            thread_id, namespace, checkpoint_id, ctype, cbytes, mtype, mbytes, parent = row
            self.storage[thread_id][namespace][checkpoint_id] = (
                (ctype, bytes(cbytes)),
                (mtype, bytes(mbytes)),
                parent,
            )
        for row in self._connection.execute(
            "SELECT thread_id, checkpoint_ns, channel, version_type, version_value, "
            "value_type, value_bytes FROM langgraph_checkpoint_blobs"
        ):
            thread_id, namespace, channel, vtype, vvalue, value_type, value_bytes = row
            version = json.loads(vvalue) if vtype == "json" else vvalue
            self.blobs[(thread_id, namespace, channel, version)] = (
                value_type,
                bytes(value_bytes),
            )
        for row in self._connection.execute(
            "SELECT thread_id, checkpoint_ns, checkpoint_id, task_id, write_index, channel, "
            "value_type, value_bytes, task_path FROM langgraph_checkpoint_writes"
        ):
            thread_id, namespace, checkpoint_id, task_id, index, channel, value_type, value_bytes, task_path = row
            self.writes[(thread_id, namespace, checkpoint_id)][(task_id, int(index))] = (
                task_id,
                channel,
                (value_type, bytes(value_bytes)),
                task_path,
            )

    def _persist(self) -> None:
        with self._persist_lock:
            self._connection.execute("DELETE FROM langgraph_checkpoints")
            self._connection.execute("DELETE FROM langgraph_checkpoint_blobs")
            self._connection.execute("DELETE FROM langgraph_checkpoint_writes")
            for thread_id, namespaces in list(self.storage.items()):
                for namespace, checkpoints in list(namespaces.items()):
                    for checkpoint_id, (checkpoint, metadata, parent) in list(checkpoints.items()):
                        self._connection.execute(
                            "INSERT INTO langgraph_checkpoints VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                            (thread_id, namespace, checkpoint_id, checkpoint[0], checkpoint[1], metadata[0], metadata[1], parent),
                        )
            for (thread_id, namespace, channel, version), (value_type, value_bytes) in list(self.blobs.items()):
                self._connection.execute(
                    "INSERT INTO langgraph_checkpoint_blobs VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (thread_id, namespace, channel, "json", json.dumps(version, default=str), value_type, value_bytes),
                )
            for (thread_id, namespace, checkpoint_id), writes in list(self.writes.items()):
                for (task_id, index), (_, channel, value, task_path) in list(writes.items()):
                    self._connection.execute(
                        "INSERT INTO langgraph_checkpoint_writes VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (thread_id, namespace, checkpoint_id, task_id, index, channel, value[0], value[1], task_path),
                    )
            self._connection.commit()

    def put(self, config: RunnableConfig, checkpoint: Checkpoint, metadata: CheckpointMetadata, new_versions: ChannelVersions) -> RunnableConfig:
        result = super().put(config, checkpoint, metadata, new_versions)
        self._persist()
        return result

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], task_id: str, task_path: str = "") -> None:
        super().put_writes(config, writes, task_id, task_path)
        self._persist()

    def delete_thread(self, thread_id: str) -> None:
        super().delete_thread(thread_id)
        self._persist()
