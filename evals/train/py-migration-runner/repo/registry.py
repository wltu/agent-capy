from dataclasses import dataclass


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    up_sql: str
    down_sql: str


def order_migrations(migrations: list[Migration]) -> list[Migration]:
    # BUG: lexical sort puts "10" before "2" and ignores duplicates
    return sorted(migrations, key=lambda m: str(m.version))
