from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from smooth_code.sessions import storage
from smooth_code.utils.exceptions import MemoryStoreError, SessionError

MAX_ENTRIES = 64
_MAX_BYTES = 256_000
_HEADER = "# Smooth Code Memory\n"
_REVISION = re.compile(r"<!-- smooth-code-memory v1 ([0-9a-f]{32}) -->\n")
_SECTION = re.compile(r"\n## (mem_[0-9a-f]{32})\n\n```json\n([^\n]+)\n```\n")

MemoryID = Annotated[str, StringConstraints(pattern=r"^mem_[0-9a-f]{32}$")]
MemoryText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=400)]
Category = Literal["preference", "correction", "project_knowledge", "reference"]


class Scope(StrEnum):
    USER = "user"
    PROJECT = "project"

    def accepts(self, category: Category) -> bool:
        return category in ("preference", "correction") if self is Scope.USER else category != "preference"


class _RecordModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True, frozen=True)


class Source(_RecordModel):
    session_id: Annotated[str, StringConstraints(pattern=r"^session_[0-9a-f]{32}$")]
    message_id: Annotated[str, StringConstraints(pattern=r"^message_[1-9][0-9]*$", max_length=30)]


class Entry(_RecordModel):
    id: MemoryID
    category: Category
    text: MemoryText
    source: Source


@dataclass(frozen=True)
class Snapshot:
    revision: str | None = None
    entries: tuple[Entry, ...] = ()


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


class MemoryStore:
    def __init__(self, directory: Path, scope: Scope) -> None:
        self.directory = directory
        self.scope = scope
        self.path = directory / "memory.md"

    def load(self) -> Snapshot:
        with _storage_errors():
            if not self._directory(create=False):
                return Snapshot()
            try:
                with storage.checked(self.path, missing=True).open("rb") as handle:
                    raw = handle.read(_MAX_BYTES + 1)
            except FileNotFoundError:
                return Snapshot()
            if len(raw) > _MAX_BYTES:
                raise MemoryStoreError("记忆文件超过大小限制。")
            text = raw.decode("utf-8")
            revision = _REVISION.match(text, len(_HEADER))
            if not text.startswith(_HEADER) or revision is None:
                raise MemoryStoreError("记忆文件格式无效，已保留原件。")
            offset = revision.end()
            entries: list[Entry] = []
            while offset < len(text):
                section = _SECTION.match(text, offset)
                if section is None:
                    raise MemoryStoreError("记忆文件格式无效，已保留原件。")
                entry = Entry.model_validate_json(section[2])
                if section[1] != entry.id or not self.scope.accepts(entry.category):
                    raise MemoryStoreError("记忆记录与存储范围不一致。")
                entries.append(entry)
                offset = section.end()
            if len(entries) > MAX_ENTRIES or len({entry.id for entry in entries}) != len(entries):
                raise MemoryStoreError("记忆文件的条目数量或 ID 无效。")
            return Snapshot(hashlib.sha256(raw).hexdigest(), tuple(entries))

    def commit(self, base: Snapshot, entries: tuple[Entry, ...]) -> bool:
        if base.entries == entries:
            return True
        with _storage_errors(), self._lock():
            if self.load().revision != base.revision:
                return False
            self._write(entries)
        return True

    def clear(self, identifier: str | None) -> bool:
        if identifier is not None and not re.fullmatch(r"mem_[0-9a-f]{32}", identifier):
            raise MemoryStoreError("记忆 ID 无效。")
        with _storage_errors(), self._lock():
            if identifier is None:
                # A new revision also invalidates analyses that started before the first entry existed.
                self._write(())
                return True
            old = self.load().entries
            remaining = tuple(entry for entry in old if entry.id != identifier)
            if remaining == old:
                return False
            self._write(remaining)
            return True

    def _directory(self, *, create: bool) -> bool:
        # Check each parent before descending, including Windows junctions.
        for directory in (*reversed(self.directory.parents), self.directory):
            if create:
                directory.mkdir(mode=0o700, exist_ok=True)
            storage.checked(directory, directory=True, missing=not create)
            if not directory.exists():
                return False
        return True

    @contextmanager
    def _lock(self) -> Iterator[None]:
        self._directory(create=True)
        with storage.exclusive_lock(self.directory / ".memory.lock"):
            yield

    def _write(self, entries: tuple[Entry, ...]) -> None:
        if (len(entries) > MAX_ENTRIES or len({entry.id for entry in entries}) != len(entries)
                or any(not self.scope.accepts(entry.category) for entry in entries)):
            raise MemoryStoreError("记忆条目不符合存储范围或数量限制。")
        if not self._directory(create=False):
            raise MemoryStoreError("记忆目录已不存在。")
        if self.scope is Scope.PROJECT:
            ignore = storage.checked(self.directory / ".gitignore", missing=True)
            existing = ignore.read_bytes() if ignore.exists() else b""
            if not existing.splitlines() or existing.splitlines()[-1] != b"*":
                prefix = existing.rstrip(b"\r\n") + b"\n" if existing else b""
                storage.atomic_bytes(ignore, prefix + b"*\n")
        text = _HEADER + f"<!-- smooth-code-memory v1 {uuid4().hex} -->\n"
        text += "".join(f"\n## {entry.id}\n\n```json\n{entry.model_dump_json()}\n```\n" for entry in entries)
        storage.atomic_bytes(self.path, text.encode("utf-8"))


@contextmanager
def _storage_errors() -> Iterator[None]:
    try:
        yield
    except (OSError, UnicodeError, ValidationError, SessionError):
        raise MemoryStoreError("无法安全读写记忆文件，已保留现有记录。") from None
