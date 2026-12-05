import re
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from pydantic import ValidationError

from smooth_code.sessions import storage
from smooth_code.teams.models import TeamState
from smooth_code.utils.exceptions import SessionError, TeamError


def checked_directory(path: Path, *, create: bool = False) -> None:
    try:
        for directory in (*reversed(path.parents), path):
            if create:
                directory.mkdir(exist_ok=True, mode=0o700)
            storage.checked(directory, directory=True)
    except (OSError, SessionError):
        raise TeamError("团队存储目录缺失或不安全。") from None


class TeamStore:
    def __init__(self, root: Path, team: str) -> None:
        if not re.fullmatch(r"team_[0-9a-f]{32}", team):
            raise TeamError("团队 ID 无效。")
        self.id = team
        self.directory = root / team
        self._manifest = self.directory / "team.json"

    def initialize(self, state: TeamState) -> None:
        checked_directory(self.directory.parent, create=True)
        try:
            self.directory.mkdir(mode=0o700)
            (self.directory / "worktrees").mkdir(mode=0o700)
            (self.directory / "audit").mkdir(mode=0o700)
            (self.directory / "logs").mkdir(mode=0o700)
        except OSError:
            raise TeamError("无法创建独立团队目录。") from None
        self.save(state)

    def load(self) -> TeamState:
        checked_directory(self.directory)
        try:
            state = TeamState.model_validate(storage.read_json(self._manifest))
        except (ValidationError, OSError, SessionError):
            raise TeamError("无法读取团队记录。") from None
        if state.team_id != self.id:
            raise TeamError("团队记录 ID 不匹配。")
        return state

    def save(self, state: TeamState) -> None:
        try:
            storage.atomic_bytes(self._manifest, storage.encode(state.model_dump(mode="json")))
        except (OSError, SessionError):
            raise TeamError("无法保存团队进度。") from None

    def test_log(self, attempt: int, text: str) -> str:
        directory = self.directory / "logs"
        checked_directory(directory)
        path = directory / f"test_{attempt}.txt"
        try:
            storage.atomic_bytes(path, text.encode("utf-8"), replace=False)
        except (OSError, SessionError):
            raise TeamError("无法保存测试日志。") from None
        return str(path)

    @contextmanager
    def lock(self) -> Iterator[None]:
        checked_directory(self.directory)
        try:
            with storage.exclusive_lock(self.directory / ".team.lock"):
                yield
        except SessionError:
            raise TeamError("团队正在执行或无法锁定团队目录。") from None
