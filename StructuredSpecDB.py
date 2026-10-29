"""
StructuredSpecDB: SQLite database for structured spec data.
Stores parsed tables, IE definitions, and cause values for exact lookups.
"""
import sqlite3
import json
import os
from settings import config

DEFAULT_DB_PATH = config.get("STRUCTURED_DB_PATH", "baseline/structured.db")


class StructuredSpecDB:
    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else '.', exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cur = self.conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS spec_tables (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                spec_id TEXT,
                section TEXT,
                table_caption TEXT,
                headers TEXT,
                raw_markdown TEXT,
                version TEXT
            );

            CREATE TABLE IF NOT EXISTS table_rows (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                table_id INTEGER REFERENCES spec_tables(id),
                row_index INTEGER,
                row_json TEXT
            );

            CREATE TABLE IF NOT EXISTS ie_definitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                spec_id TEXT,
                section TEXT,
                message_name TEXT,
                ie_name TEXT,
                presence TEXT,
                ie_range TEXT,
                ie_type TEXT,
                semantics TEXT,
                criticality TEXT
            );

            CREATE TABLE IF NOT EXISTS cause_values (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                spec_id TEXT,
                section TEXT,
                cause_group TEXT,
                cause_value INTEGER,
                cause_name TEXT,
                description TEXT
            );

            CREATE INDEX IF NOT EXISTS idx_ie_message ON ie_definitions(message_name);
            CREATE INDEX IF NOT EXISTS idx_ie_name ON ie_definitions(ie_name);
            CREATE INDEX IF NOT EXISTS idx_ie_presence ON ie_definitions(presence);
            CREATE INDEX IF NOT EXISTS idx_cause_group ON cause_values(cause_group);
            CREATE INDEX IF NOT EXISTS idx_cause_value ON cause_values(cause_value);
            CREATE INDEX IF NOT EXISTS idx_cause_spec ON cause_values(spec_id);
        """)
        self.conn.commit()

    # ── Insert Methods ──────────────────────────────────────────────────

    def insert_table(self, spec_id: str, section: str, caption: str,
                     headers: list[str], rows: list[dict], version: str = "",
                     raw_markdown: str = "") -> int:
        """Insert a parsed table and its rows. Returns the table ID."""
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO spec_tables (spec_id, section, table_caption, headers, raw_markdown, version) VALUES (?, ?, ?, ?, ?, ?)",
            (spec_id, section, caption, json.dumps(headers), raw_markdown, version)
        )
        table_id = cur.lastrowid
        for idx, row in enumerate(rows):
            cur.execute(
                "INSERT INTO table_rows (table_id, row_index, row_json) VALUES (?, ?, ?)",
                (table_id, idx, json.dumps(row, ensure_ascii=False))
            )
        self.conn.commit()
        return table_id

    def insert_ie_definition(self, ie_def: dict):
        """Insert a single IE definition."""
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO ie_definitions (spec_id, section, message_name, ie_name, presence, ie_range, ie_type, semantics, criticality) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ie_def.get('spec_id', ''), ie_def.get('section', ''), ie_def.get('message_name', ''),
             ie_def.get('ie_name', ''), ie_def.get('presence', ''), ie_def.get('ie_range', ''),
             ie_def.get('ie_type', ''), ie_def.get('semantics', ''), ie_def.get('criticality', ''))
        )
        self.conn.commit()

    def insert_cause_value(self, cv: dict):
        """Insert a single cause value."""
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO cause_values (spec_id, section, cause_group, cause_value, cause_name, description) VALUES (?, ?, ?, ?, ?, ?)",
            (cv.get('spec_id', ''), cv.get('section', ''), cv.get('cause_group', ''),
             cv.get('cause_value', 0), cv.get('cause_name', ''), cv.get('description', ''))
        )
        self.conn.commit()

    def bulk_insert_ie_definitions(self, ie_defs: list[dict]):
        """Bulk insert IE definitions."""
        cur = self.conn.cursor()
        cur.executemany(
            "INSERT INTO ie_definitions (spec_id, section, message_name, ie_name, presence, ie_range, ie_type, semantics, criticality) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(d.get('spec_id', ''), d.get('section', ''), d.get('message_name', ''),
              d.get('ie_name', ''), d.get('presence', ''), d.get('ie_range', ''),
              d.get('ie_type', ''), d.get('semantics', ''), d.get('criticality', ''))
             for d in ie_defs]
        )
        self.conn.commit()

    def bulk_insert_cause_values(self, cause_vals: list[dict]):
        """Bulk insert cause values."""
        cur = self.conn.cursor()
        cur.executemany(
            "INSERT INTO cause_values (spec_id, section, cause_group, cause_value, cause_name, description) VALUES (?, ?, ?, ?, ?, ?)",
            [(cv.get('spec_id', ''), cv.get('section', ''), cv.get('cause_group', ''),
              cv.get('cause_value', 0), cv.get('cause_name', ''), cv.get('description', ''))
             for cv in cause_vals]
        )
        self.conn.commit()

    # ── Query Methods ───────────────────────────────────────────────────

    def query_cause_values(self, cause_group: str = None, cause_value: int = None,
                           spec_id: str = None, return_all: bool = False) -> list[dict]:
        """Query cause values with optional filters."""
        conditions = []
        params = []
        if cause_group:
            conditions.append("cause_group = ?")
            params.append(cause_group)
        if cause_value is not None:
            conditions.append("cause_value = ?")
            params.append(cause_value)
        if spec_id:
            conditions.append("spec_id = ?")
            params.append(spec_id)

        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"SELECT * FROM cause_values{where} ORDER BY cause_value"

        cur = self.conn.cursor()
        cur.execute(query, params)
        return [dict(row) for row in cur.fetchall()]

    def query_ie_definitions(self, message_name: str = None, ie_name: str = None,
                             presence: str = None, spec_id: str = None) -> list[dict]:
        """Query IE definitions with optional filters."""
        conditions = []
        params = []
        if message_name:
            conditions.append("LOWER(message_name) LIKE ?")
            params.append(f"%{message_name.lower()}%")
        if ie_name:
            conditions.append("LOWER(ie_name) LIKE ?")
            params.append(f"%{ie_name.lower()}%")
        if presence:
            conditions.append("presence = ?")
            params.append(presence)
        if spec_id:
            conditions.append("spec_id = ?")
            params.append(spec_id)

        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        query = f"SELECT * FROM ie_definitions{where}"

        cur = self.conn.cursor()
        cur.execute(query, params)
        return [dict(row) for row in cur.fetchall()]

    def query_table(self, search_query: str = "", spec_id: str = None,
                    ie_name: str = None, cause_value: int = None,
                    cause_group: str = None, message_name: str = None,
                    presence: str = None,
                    return_format: str = "filtered") -> dict:
        """Unified table query with fallback chain.

        Tries structured SQL first, then returns what it finds.
        The caller (AgentController) handles fallback to vector search.
        """
        # Try cause value lookup
        if cause_value is not None or cause_group:
            results = self.query_cause_values(
                cause_group=cause_group, cause_value=cause_value, spec_id=spec_id
            )
            if results:
                return {"source": "structured_db", "type": "cause_values", "results": results}

        # Try IE definition lookup
        if ie_name or message_name or presence:
            results = self.query_ie_definitions(
                message_name=message_name, ie_name=ie_name,
                presence=presence, spec_id=spec_id
            )
            if results:
                return {"source": "structured_db", "type": "ie_definitions", "results": results}

        # Try searching cause values by name
        if search_query:
            cur = self.conn.cursor()
            cur.execute(
                "SELECT * FROM cause_values WHERE LOWER(cause_name) LIKE ? ORDER BY cause_value",
                (f"%{search_query.lower()}%",)
            )
            results = [dict(row) for row in cur.fetchall()]
            if results:
                return {"source": "structured_db", "type": "cause_values", "results": results}

            # Search IE definitions by name
            cur.execute(
                "SELECT * FROM ie_definitions WHERE LOWER(ie_name) LIKE ? OR LOWER(message_name) LIKE ?",
                (f"%{search_query.lower()}%", f"%{search_query.lower()}%")
            )
            results = [dict(row) for row in cur.fetchall()]
            if results:
                return {"source": "structured_db", "type": "ie_definitions", "results": results}

        return {"source": "none", "type": "none", "results": [], "message": "No matching data found in structured DB"}

    def get_stats(self) -> dict:
        """Return database statistics."""
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM spec_tables")
        n_tables = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM ie_definitions")
        n_ies = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM cause_values")
        n_causes = cur.fetchone()[0]
        return {"tables": n_tables, "ie_definitions": n_ies, "cause_values": n_causes}

    def close(self):
        self.conn.close()
