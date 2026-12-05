import os
import re
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from smooth_code.sessions import storage
from smooth_code.sessions.journal import SessionJournal, now
from smooth_code.utils.exceptions import SessionError
from smooth_code.utils.metrics import Metric, summarize

_ID = re.compile(r"session_[0-9a-f]{32}")


class SessionManager:
    def __init__(self, workspace: Path, *, storage_project: Path | None = None) -> None:
        try:
            self.workspace = workspace.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            raise SessionError("会话工作区不可访问。") from None
        if not self.workspace.is_dir():
            raise SessionError("会话工作区必须是目录。")
        project = self.workspace if storage_project is None else storage_project.resolve(strict=True)
        self.root = project / "data" / "sessions"

    def create(self) -> str:
        with _storage_errors():
            self._base(create=True)
            ignore = self.root / ".gitignore"
            with storage.exclusive_lock(self.root / ".initialize.lock", wait=1):
                existing = storage.checked(ignore).read_bytes() if ignore.exists() else b""
                if not existing.splitlines() or existing.splitlines()[-1] != b"*":
                    storage.atomic_bytes(ignore, existing + (b"\n" if existing else b"") + b"*\n")

            identifier = f"session_{uuid4().hex}"
            pending = self.root / f".new-{identifier}"
            pending.mkdir(mode=0o700)
            for name in ("requests", "tool_outputs"):
                (pending / name).mkdir(mode=0o700)
            for name in ("transcript.jsonl", "events.jsonl"):
                storage.atomic_bytes(pending / name, b"")
            metadata = {"id": identifier, "workspace": str(self.workspace), "created_at": now(), "version": 1}
            storage.atomic_bytes(pending / "session.json", storage.encode(metadata))
            storage.atomic_bytes(pending / "summary.json", storage.encode({"version": 1, "summary": None}))
            SessionJournal(pending, metadata).snapshot()
            os.replace(pending, self.root / identifier)
            storage.sync_directory(self.root)
            return identifier

    @contextmanager
    def open(self, identifier: str, *, secret: str = "", secrets: tuple[str, ...] = (),
             writable: bool = False) -> Iterator[SessionJournal]:
        with _storage_errors(), self._locked(identifier) as directory:
            yield SessionJournal(directory, self._metadata(directory), secret=secret, secrets=secrets, repair=writable)

    def list(self) -> list[dict]:
        with _storage_errors():
            if not self._base(create=False):
                return []
            entries = []
            for directory in self.root.iterdir():
                if not _ID.fullmatch(directory.name):
                    continue
                try:
                    metadata = self._metadata(directory)
                except (SessionError, FileNotFoundError):
                    continue
                try:
                    state = storage.read_json(directory / "state.json")
                except SessionError:
                    state = {"status": "unknown"}
                entries.append(metadata | {"status": state.get("status", "unknown")})
            return sorted(entries, key=lambda item: (item["created_at"], item["id"]), reverse=True)

    def status(self, identifier: str) -> dict:
        with _storage_errors():
            directory = self._session_directory(identifier)
            self._metadata(directory)
            state = storage.read_json(directory / "state.json")
            try:
                metrics = summarize(
                    Metric.model_validate(row.get("metric"))
                    for row in storage.read_lines(directory / "events.jsonl")
                    if row.get("kind") == "metric"
                )
            except ValidationError:
                raise SessionError("会话指标记录格式无效。") from None
            return {
                "id": identifier, "status": state.get("status"), "turn": state.get("turn"),
                "model_steps": state.get("model_steps"), "incomplete": state.get("incomplete"),
                "permission_mode": state.get("permission_mode"), "updated_at": state.get("updated_at"),
                "pending_tools": len(state.get("pending_tool_calls") or []), "metrics": metrics,
            }

    def export(self, identifier: str, destination: Path) -> None:
        with self.open(identifier) as journal:
            target = destination.absolute()
            try:
                resolved = target.resolve()
            except (OSError, RuntimeError):
                raise SessionError("导出目标路径不可访问。") from None
            parts = tuple(part.casefold() for part in resolved.parts)
            if (target.name.casefold() == "auth.json" or resolved.name.casefold() == "auth.json"
                    or any(pair == ("data", "sessions") for pair in zip(parts, parts[1:]))):
                raise SessionError("导出目标属于受保护的会话文件或凭据文件。")
            try:
                data = b"".join(storage.encode(row.model_dump(mode="json", exclude_none=True)) for row in journal.records)
                storage.atomic_bytes(target, data, replace=False)
            except FileExistsError:
                raise SessionError("导出目标已存在，不会覆盖。") from None

    def delete(self, identifier: str) -> None:
        with _storage_errors(), self._locked(identifier) as directory:
            self._metadata(directory)
            tombstone = self.root / f".deleted-{identifier}-{uuid4().hex}"
            if directory.resolve().parent != self.root or tombstone.resolve().parent != self.root:
                raise SessionError("无法确认会话删除路径。")
            os.replace(directory, tombstone)
            storage.sync_directory(self.root)
            shutil.rmtree(tombstone)

    def _base(self, *, create: bool) -> bool:
        for location in (self.root.parent, self.root):
            if create:
                location.mkdir(mode=0o700, exist_ok=True)
            storage.checked(location, directory=True, missing=not create)
            if not location.exists():
                return False
        return True

    def _session_directory(self, identifier: str) -> Path:
        if not _ID.fullmatch(identifier):
            raise SessionError("会话 ID 格式无效。")
        if not self._base(create=False):
            raise SessionError("会话不存在。")
        return storage.checked(self.root / identifier, directory=True)

    @contextmanager
    def _locked(self, identifier: str) -> Iterator[Path]:
        directory = self._session_directory(identifier)
        locks = self.root / ".locks"
        locks.mkdir(mode=0o700, exist_ok=True)
        storage.checked(locks, directory=True)
        with storage.exclusive_lock(locks / f"{identifier}.lock"):
            yield storage.checked(directory, directory=True)

    def _metadata(self, directory: Path) -> dict:
        storage.checked(directory, directory=True)
        data = storage.read_json(directory / "session.json")
        if (data.get("id") != directory.name or data.get("version") != 1
                or data.get("workspace") != str(self.workspace) or not isinstance(data.get("created_at"), str)):
            raise SessionError("会话元数据无效，或会话不属于当前工作区。")
        return data


@contextmanager
def _storage_errors() -> Iterator[None]:
    try:
        yield
    except (OSError, UnicodeError):
        raise SessionError("无法读取或写入会话存储。") from None
