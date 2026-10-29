"""
ASN1Parser: Extracts and parses ASN.1 definition blocks from 3GPP DOCX specs.
Detects ASN.1 by monospace font paragraphs containing '::=' patterns.
"""
import re
from docx import Document as DocParser
import docx
from MetadataAwareChunker import addExtraDocumentWideMetadataForContext


class ASN1Definition:
    """Represents a parsed ASN.1 type definition."""
    def __init__(self, name: str, def_type: str, raw_text: str,
                 fields: list[dict] = None, spec_id: str = "", section: str = ""):
        self.name = name
        self.def_type = def_type  # SEQUENCE, CHOICE, ENUMERATED, INTEGER, etc.
        self.raw_text = raw_text
        self.fields = fields or []
        self.spec_id = spec_id
        self.section = section


# Font names commonly used for ASN.1 blocks in 3GPP specs
MONOSPACE_FONTS = {'courier new', 'courier', 'consolas', 'monospace', 'liberation mono',
                   'lucida console', 'andale mono', 'dejavu sans mono'}

DEFINITION_PATTERN = re.compile(r'^(\S[\w-]+)\s*::=\s*(\w+)', re.MULTILINE)
FIELD_PATTERN = re.compile(r'^\s+([\w-]+)\s+([\w-]+[\w\s\(\)\.\-]*?)(?:\s+OPTIONAL)?\s*,?\s*$')


class ASN1Parser:
    """Extracts ASN.1 blocks from DOCX and parses them into structured definitions."""

    def extract_asn1_from_docx(self, filepath: str) -> list[ASN1Definition]:
        """Extract all ASN.1 definitions from a DOCX file."""
        f = open(filepath, 'rb')
        try:
            doc = DocParser(f)
        except Exception:
            print(f"Cannot parse {filepath}")
            return []

        # Get doc-wide metadata
        first_text = ""
        for p in doc.paragraphs[:20]:
            first_text += p.text + "\n"
        doc_meta = addExtraDocumentWideMetadataForContext(first_text, filepath)
        spec_id = doc_meta.get('docID', '')

        # Collect ASN.1 blocks
        current_section = ""
        asn1_blocks = []
        current_block_lines = []
        in_asn1_block = False

        for part in doc.iter_inner_content():
            if isinstance(part, docx.text.paragraph.Paragraph):
                if part.style and part.style.name.startswith('Heading'):
                    # Flush any open block
                    if current_block_lines:
                        asn1_blocks.append(("\n".join(current_block_lines), current_section))
                        current_block_lines = []
                        in_asn1_block = False
                    current_section = part.text.split("\t")[0]
                    continue

                # Check if this paragraph is ASN.1 (monospace font or contains ::=)
                is_monospace = self._is_monospace_paragraph(part)
                has_definition = '::=' in part.text

                if has_definition or (is_monospace and in_asn1_block):
                    current_block_lines.append(part.text)
                    in_asn1_block = True
                elif is_monospace and part.text.strip():
                    # Could be continuation of ASN.1 (indented content)
                    if part.text.strip().startswith(('--', '{', '}', '...')) or \
                       any(kw in part.text for kw in ['OPTIONAL', 'SEQUENCE', 'CHOICE', 'ENUMERATED',
                                                       'INTEGER', 'BIT STRING', 'OCTET STRING', 'NULL']):
                        current_block_lines.append(part.text)
                        in_asn1_block = True
                    else:
                        # End of ASN.1 block
                        if current_block_lines:
                            asn1_blocks.append(("\n".join(current_block_lines), current_section))
                            current_block_lines = []
                        in_asn1_block = False
                else:
                    # Non-monospace paragraph: flush block
                    if current_block_lines:
                        asn1_blocks.append(("\n".join(current_block_lines), current_section))
                        current_block_lines = []
                    in_asn1_block = False

        # Flush last block
        if current_block_lines:
            asn1_blocks.append(("\n".join(current_block_lines), current_section))

        # Parse blocks into definitions
        definitions = []
        for block_text, section in asn1_blocks:
            defs = self._parse_block(block_text, spec_id, section)
            definitions.extend(defs)

        return definitions

    def _is_monospace_paragraph(self, paragraph) -> bool:
        """Check if a paragraph uses a monospace font."""
        for run in paragraph.runs:
            if run.font and run.font.name:
                if run.font.name.lower() in MONOSPACE_FONTS:
                    return True
        # Also check paragraph style
        if paragraph.style and paragraph.style.font and paragraph.style.font.name:
            if paragraph.style.font.name.lower() in MONOSPACE_FONTS:
                return True
        return False

    def _parse_block(self, block_text: str, spec_id: str, section: str) -> list[ASN1Definition]:
        """Parse a text block that may contain one or more ASN.1 definitions."""
        definitions = []

        # Find all top-level definitions (Name ::= TYPE)
        for match in DEFINITION_PATTERN.finditer(block_text):
            name = match.group(1)
            def_type = match.group(2)

            # Extract the full definition body (from ::= to the next definition or end)
            start = match.start()
            # Find end: next definition or end of block
            next_match = DEFINITION_PATTERN.search(block_text, match.end())
            end = next_match.start() if next_match else len(block_text)
            raw_text = block_text[start:end].strip()

            # Parse fields for SEQUENCE/CHOICE types
            fields = []
            if def_type in ('SEQUENCE', 'CHOICE', 'SET'):
                fields = self._parse_fields(raw_text)

            definition = ASN1Definition(
                name=name,
                def_type=def_type,
                raw_text=raw_text,
                fields=fields,
                spec_id=spec_id,
                section=section
            )
            definitions.append(definition)

        return definitions

    def _parse_fields(self, definition_text: str) -> list[dict]:
        """Parse fields from a SEQUENCE/CHOICE definition."""
        fields = []

        # Find content between { and }
        brace_start = definition_text.find('{')
        brace_end = definition_text.rfind('}')
        if brace_start == -1 or brace_end == -1:
            return fields

        body = definition_text[brace_start + 1:brace_end]

        for line in body.split('\n'):
            line = line.strip().rstrip(',')
            if not line or line.startswith('--') or line == '...':
                continue

            is_optional = 'OPTIONAL' in line
            line_clean = line.replace('OPTIONAL', '').strip()

            parts = line_clean.split(None, 1)
            if len(parts) >= 2:
                field_name = parts[0]
                field_type = parts[1].strip().rstrip(',')
                # Skip ASN.1 keywords that aren't field names
                if field_name in ('{', '}', '...', '--'):
                    continue
                fields.append({
                    'field_name': field_name,
                    'field_type': field_type,
                    'is_optional': is_optional,
                })

        return fields


class ASN1Store:
    """SQLite storage for parsed ASN.1 definitions."""

    def __init__(self, db_path: str = None):
        import sqlite3
        import os
        if db_path is None:
            db_path = config.get("STRUCTURED_DB_PATH", "baseline/structured.db")
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path) if os.path.dirname(db_path) else '.', exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cur = self.conn.cursor()
        cur.executescript("""
            CREATE TABLE IF NOT EXISTS asn1_definitions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                spec_id TEXT,
                section TEXT,
                name TEXT,
                def_type TEXT,
                raw_text TEXT
            );

            CREATE TABLE IF NOT EXISTS asn1_fields (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                definition_id INTEGER REFERENCES asn1_definitions(id),
                field_name TEXT,
                field_type TEXT,
                is_optional INTEGER,
                field_order INTEGER
            );

            CREATE INDEX IF NOT EXISTS idx_asn1_name ON asn1_definitions(name);
            CREATE INDEX IF NOT EXISTS idx_asn1_spec ON asn1_definitions(spec_id);
        """)
        self.conn.commit()

    def insert_definition(self, asn1_def: ASN1Definition) -> int:
        """Insert an ASN.1 definition and its fields."""
        cur = self.conn.cursor()
        cur.execute(
            "INSERT INTO asn1_definitions (spec_id, section, name, def_type, raw_text) VALUES (?, ?, ?, ?, ?)",
            (asn1_def.spec_id, asn1_def.section, asn1_def.name, asn1_def.def_type, asn1_def.raw_text)
        )
        def_id = cur.lastrowid
        for idx, field in enumerate(asn1_def.fields):
            cur.execute(
                "INSERT INTO asn1_fields (definition_id, field_name, field_type, is_optional, field_order) VALUES (?, ?, ?, ?, ?)",
                (def_id, field['field_name'], field['field_type'], int(field.get('is_optional', False)), idx)
            )
        self.conn.commit()
        return def_id

    def bulk_insert_definitions(self, definitions: list[ASN1Definition]):
        """Bulk insert multiple ASN.1 definitions."""
        for d in definitions:
            self.insert_definition(d)

    def lookup(self, message_name: str = None, ie_name: str = None,
               spec_id: str = None) -> list[dict]:
        """Look up ASN.1 definitions by name."""
        conditions = []
        params = []

        search_name = message_name or ie_name
        if search_name:
            conditions.append("LOWER(name) LIKE ?")
            params.append(f"%{search_name.lower()}%")
        if spec_id:
            conditions.append("spec_id = ?")
            params.append(spec_id)

        where = " WHERE " + " AND ".join(conditions) if conditions else ""
        cur = self.conn.cursor()
        cur.execute(f"SELECT * FROM asn1_definitions{where}", params)

        results = []
        for row in cur.fetchall():
            row_dict = dict(row)
            # Get fields
            cur.execute(
                "SELECT field_name, field_type, is_optional FROM asn1_fields WHERE definition_id = ? ORDER BY field_order",
                (row_dict['id'],)
            )
            row_dict['fields'] = [dict(f) for f in cur.fetchall()]
            results.append(row_dict)

        return results

    def get_stats(self) -> dict:
        cur = self.conn.cursor()
        cur.execute("SELECT COUNT(*) FROM asn1_definitions")
        n_defs = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM asn1_fields")
        n_fields = cur.fetchone()[0]
        return {"definitions": n_defs, "fields": n_fields}

    def close(self):
        self.conn.close()


# Import config at module level for ASN1Store default path
from settings import config
