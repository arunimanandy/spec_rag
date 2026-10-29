"""
TableParser: Extracts tables from DOCX files with proper row/column structure.
Parses IE definition tables and cause value tables into structured data.
"""
import re
from docx import Document as DocParser
import docx
from MetadataAwareChunker import parse_table_to_text, extract_protocol_from_path, addExtraDocumentWideMetadataForContext


class ParsedTable:
    """Represents a table extracted from a DOCX file with full structure."""
    def __init__(self, headers: list[str], rows: list[dict], caption: str = "",
                 spec_id: str = "", section: str = "", version: str = "", raw_text: str = ""):
        self.headers = headers
        self.rows = rows
        self.caption = caption
        self.spec_id = spec_id
        self.section = section
        self.version = version
        self.raw_text = raw_text


class TableParser:
    """Extracts and parses tables from DOCX files."""

    # Patterns for detecting IE definition table headers
    IE_TABLE_HEADERS = {'ie/group name', 'ie name', 'presence', 'range',
                        'ie type and reference', 'ie type', 'semantics description',
                        'semantics', 'criticality'}

    CAUSE_PATTERN = re.compile(r'cause\s', re.IGNORECASE)

    def extract_tables_from_docx(self, filepath: str) -> list[ParsedTable]:
        """Extract all tables from a DOCX file with structure preserved."""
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
        version = doc_meta.get('version', '')

        tables = []
        current_section = ""
        current_section_full = ""
        prev_paragraph_text = ""

        for part in doc.iter_inner_content():
            if isinstance(part, docx.text.paragraph.Paragraph):
                if part.style and part.style.name.startswith('Heading'):
                    current_section = part.text.split("\t")[0]
                    current_section_full = part.text
                prev_paragraph_text = part.text
            elif isinstance(part, docx.table.Table):
                parsed = self._parse_docx_table(part)
                if parsed and parsed.headers:
                    parsed.section = current_section
                    parsed.spec_id = spec_id
                    parsed.version = version
                    # Use preceding paragraph as caption hint
                    if prev_paragraph_text.strip().startswith("Table"):
                        parsed.caption = prev_paragraph_text.strip()
                    # Store full section heading for message name extraction
                    parsed._section_full = current_section_full
                    tables.append(parsed)

        return tables

    def _parse_docx_table(self, table) -> ParsedTable:
        """Parse a python-docx table into a ParsedTable with headers and row dicts."""
        raw_text = parse_table_to_text(table)

        rows_data = []
        headers = []

        for row_idx, row in enumerate(table.rows):
            cells = []
            for cell in row.cells:
                cells.append(cell.text.strip())

            if row_idx == 0:
                headers = cells
            else:
                row_dict = {}
                for col_idx, val in enumerate(cells):
                    if col_idx < len(headers):
                        row_dict[headers[col_idx]] = val
                    else:
                        row_dict[f"col_{col_idx}"] = val
                rows_data.append(row_dict)

        return ParsedTable(headers=headers, rows=rows_data, raw_text=raw_text)

    def extract_ie_definitions(self, filepath: str) -> list[dict]:
        """Extract IE definition tables from a spec (tables with Presence/Range columns)."""
        tables = self.extract_tables_from_docx(filepath)
        ie_defs = []

        for table in tables:
            header_lower = {h.lower().strip() for h in table.headers}
            # Check if this looks like an IE definition table
            if not (header_lower & {'presence'} and header_lower & self.IE_TABLE_HEADERS):
                continue

            # Find the message name from caption or full section heading
            section_full = getattr(table, '_section_full', table.section)
            message_name = self._extract_message_name(table.caption, section_full)

            for row in table.rows:
                ie_name = self._get_row_value(row, ['IE/Group Name', 'IE Name', 'ie/group name', 'ie name'])
                if not ie_name or ie_name.startswith('>'):
                    # Sub-IEs: strip leading > characters
                    ie_name = ie_name.lstrip('>').strip() if ie_name else ""
                if not ie_name:
                    continue

                ie_def = {
                    'spec_id': table.spec_id,
                    'section': table.section,
                    'message_name': message_name,
                    'ie_name': ie_name,
                    'presence': self._get_row_value(row, ['Presence', 'presence']),
                    'ie_range': self._get_row_value(row, ['Range', 'range']),
                    'ie_type': self._get_row_value(row, ['IE type and reference', 'IE type', 'ie type and reference', 'ie type']),
                    'semantics': self._get_row_value(row, ['Semantics description', 'Semantics', 'semantics description', 'semantics']),
                    'criticality': self._get_row_value(row, ['Criticality', 'criticality']),
                }
                ie_defs.append(ie_def)

        return ie_defs

    def extract_cause_values(self, filepath: str) -> list[dict]:
        """Extract cause value enumerations from a spec."""
        tables = self.extract_tables_from_docx(filepath)
        cause_values = []

        for table in tables:
            # Look for tables containing ENUMERATED cause values
            if not self.CAUSE_PATTERN.search(table.raw_text):
                continue

            # Parse enumerated values from the raw text
            for row in table.rows:
                ie_type_text = self._get_row_value(row, ['IE type and reference', 'IE type', 'ie type and reference'])
                if not ie_type_text or 'ENUMERATED' not in ie_type_text:
                    continue

                ie_name = self._get_row_value(row, ['IE/Group Name', 'IE Name', 'ie/group name', 'ie name'])
                cause_group = self._extract_cause_group(ie_name)

                # Parse the enumerated values
                enum_vals = self._parse_enumerated_values(ie_type_text)
                for idx, val_name in enumerate(enum_vals):
                    cause_values.append({
                        'spec_id': table.spec_id,
                        'section': table.section,
                        'cause_group': cause_group,
                        'cause_value': idx,
                        'cause_name': val_name,
                        'description': '',
                    })

        return cause_values

    def _parse_enumerated_values(self, text: str) -> list[str]:
        """Parse ENUMERATED(...) block into a list of value names."""
        # Find content after ENUMERATED
        match = re.search(r'ENUMERATED\s*\(?\s*', text)
        if not match:
            return []
        content = text[match.end():]
        # Remove trailing )
        content = content.rstrip(')')

        values = []
        for line in content.split('\n'):
            cleaned = line.strip().rstrip(',').strip()
            if cleaned and cleaned != '...' and cleaned != '(' and cleaned != ')':
                values.append(cleaned)
        return values

    def _extract_cause_group(self, ie_name: str) -> str:
        """Extract cause group from IE name like 'Radio Network Layer Cause'."""
        if not ie_name:
            return 'unknown'
        name = ie_name.lstrip('>').strip().lower()
        if 'radio network' in name:
            return 'radioNetwork'
        if 'transport' in name:
            return 'transport'
        if 'nas' in name:
            return 'nas'
        if 'protocol' in name:
            return 'protocol'
        if 'misc' in name:
            return 'misc'
        return name.replace(' ', '_')

    def _extract_message_name(self, caption: str, section: str) -> str:
        """Extract message name from table caption or section heading."""
        if caption:
            # e.g., "Table 9.2.1.1-1: INITIAL CONTEXT SETUP REQUEST"
            parts = caption.split(':')
            if len(parts) > 1:
                name = parts[1].strip()
                if name:
                    return name
        # Section heading: "9.2.1.1\tINITIAL CONTEXT SETUP REQUEST"
        if '\t' in section:
            parts = section.split('\t', 1)
            if len(parts) > 1 and parts[1].strip():
                return parts[1].strip()
        # Try splitting on first space after section number
        match = re.match(r'^[\d.]+\s+(.*)', section)
        if match:
            return match.group(1).strip()
        return section

    def _get_row_value(self, row: dict, possible_keys: list[str]) -> str:
        """Get a value from a row dict trying multiple possible key names."""
        for key in possible_keys:
            if key in row:
                return row[key]
        return ""


if __name__ == "__main__":
    parser = TableParser()
    # Test with NGAP spec
    cause_vals = parser.extract_cause_values("./data/ngap/38413-j20.docx")
    print(f"Found {len(cause_vals)} cause values")
    for cv in cause_vals:
        if cv['cause_value'] == 23 and cv['cause_group'] == 'radioNetwork':
            print(f"Value 23 in radioNetwork: {cv['cause_name']}")
