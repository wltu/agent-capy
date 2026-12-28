import sqlite3
from checksum import sql_checksum
from registry import Migration, order_migrations


class ChecksumError(Exception):
    pass


class MigrationRunner:
    def __init__(self, conn: sqlite3.Connection, migrations: list[Migration]) -> None:
        self.conn = conn
        self.migrations = order_migrations(migrations)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, name TEXT NOT NULL, checksum TEXT NOT NULL)"
        )
        self.conn.commit()

    def applied_versions(self) -> list[int]:
        cur = self.conn.execute("SELECT version FROM schema_migrations ORDER BY version")
        return [row[0] for row in cur.fetchall()]

    def migrate(self) -> list[int]:
        applied = set(self.applied_versions())
        ran: list[int] = []
        for m in self.migrations:
            if m.version in applied:
                continue
            self.conn.executescript(m.up_sql)
            self.conn.execute(
                "INSERT INTO schema_migrations (version, name, checksum) VALUES (?, ?, ?)",
                (m.version, m.name, sql_checksum(m.up_sql)),
            )
            self.conn.commit()
            ran.append(m.version)
        return ran

    def rollback(self, steps: int = 1) -> list[int]:
        raise NotImplementedError
