import os
import sqlite3
from contextlib import closing
from pathlib import Path


def user_config_directory() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    if not base.is_absolute():
        base = Path.home() / ("AppData/Local" if os.name == "nt" else ".config")
    return base / "SmoothCode"


def user_rules_directory() -> Path:
    return user_config_directory() / "permissions"


class RuleStore:
    def __init__(self, directory: Path) -> None:
        self.directory = directory.absolute()
        self._database = self.directory / "rules.sqlite3"

    def contains(self, fingerprint: str) -> bool:
        try:
            if not self._database.is_file():
                return False
            with closing(sqlite3.connect(f"{self._database.as_uri()}?mode=ro", uri=True, timeout=0.25)) as db:
                return db.execute("SELECT 1 FROM grants WHERE fingerprint = ?", (fingerprint,)).fetchone() is not None
        except (OSError, sqlite3.Error):
            return False

    def remember(self, fingerprint: str) -> None:
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        with closing(sqlite3.connect(self._database, timeout=0.25)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS grants (fingerprint TEXT PRIMARY KEY NOT NULL)")
            db.execute("INSERT OR IGNORE INTO grants VALUES (?)", (fingerprint,))
