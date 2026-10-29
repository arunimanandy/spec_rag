"""
IndexPipeline: Unified indexing pipeline for the 3GPP Expert System.
Processes specs into: ChromaDB (text chunks), SQLite (tables, IEs, cause values, ASN.1).
Supports incremental indexing and parallel processing.
"""
import os
import hashlib
import sqlite3
import time
import threading
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from DBClient import DBClient
from StructuredSpecDB import StructuredSpecDB
from ASN1Parser import ASN1Parser, ASN1Store
from TableParser import TableParser
from MetadataAwareChunker import addExtraDocumentWideMetadataForContext
from utils import RequestedChunkingType
from CollectionNames import SPECS_AND_DISCUSSIONS
from settings import config

DB_DIR_PATH = config.get("CHROMA_DIR", "baseline/db")
STRUCTURED_DB_PATH = config.get("STRUCTURED_DB_PATH", "baseline/structured.db")
DOC_DIR_PATH = "data"
DEFAULT_WORKERS = 4


class IndexPipeline:
    def __init__(self, chroma_dir=DB_DIR_PATH, structured_db_path=STRUCTURED_DB_PATH, workers=DEFAULT_WORKERS):
        self.chroma_dir = chroma_dir
        self.workers = workers
        self.structured_db_path = structured_db_path

        # ChromaDB client (thread-safe — chromadb handles locking internally)
        self.db_client = DBClient(
            embedding_model_name="BAAI/bge-m3",
            collection_name=SPECS_AND_DISCUSSIONS,
            db_dir_path=chroma_dir
        )

        # SQLite stores — each thread gets its own connection via _get_thread_local_stores()
        self._thread_local = threading.local()

        # Main-thread stores for stats
        self.structured_db = StructuredSpecDB(db_path=structured_db_path)
        self.asn1_store = ASN1Store(db_path=structured_db_path)

        # Parsers (stateless, safe to share across threads)
        self.table_parser = TableParser()
        self.asn1_parser = ASN1Parser()

        # Incremental indexing tracker
        self._tracker_lock = threading.Lock()
        self._init_index_tracker(structured_db_path)

        # Progress tracking
        self._progress_lock = threading.Lock()
        self._processed = 0
        self._total = 0
        self._skipped = 0

    def _get_thread_stores(self):
        """Get thread-local SQLite connections to avoid cross-thread issues."""
        if not hasattr(self._thread_local, 'structured_db'):
            self._thread_local.structured_db = StructuredSpecDB(db_path=self.structured_db_path)
            self._thread_local.asn1_store = ASN1Store(db_path=self.structured_db_path)
        return self._thread_local.structured_db, self._thread_local.asn1_store

    def _init_index_tracker(self, db_path: str):
        self._tracker_conn = sqlite3.connect(db_path, check_same_thread=False)
        self._tracker_conn.execute("""
            CREATE TABLE IF NOT EXISTS indexed_files (
                filepath TEXT PRIMARY KEY,
                file_hash TEXT,
                indexed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        self._tracker_conn.commit()

    def _file_hash(self, filepath: str) -> str:
        h = hashlib.sha256()
        with open(filepath, 'rb') as f:
            for chunk in iter(lambda: f.read(8192), b''):
                h.update(chunk)
        return h.hexdigest()

    def _is_already_indexed(self, filepath: str) -> bool:
        current_hash = self._file_hash(filepath)
        with self._tracker_lock:
            cur = self._tracker_conn.cursor()
            cur.execute("SELECT file_hash FROM indexed_files WHERE filepath = ?", (filepath,))
            row = cur.fetchone()
        return row is not None and row[0] == current_hash

    def _mark_indexed(self, filepath: str):
        current_hash = self._file_hash(filepath)
        with self._tracker_lock:
            self._tracker_conn.execute(
                "INSERT OR REPLACE INTO indexed_files (filepath, file_hash) VALUES (?, ?)",
                (filepath, current_hash)
            )
            self._tracker_conn.commit()

    def _update_progress(self, skipped=False):
        with self._progress_lock:
            self._processed += 1
            if skipped:
                self._skipped += 1

    def index_spec(self, filepath: str, doc_dir: str, filename: str, force: bool = False):
        """Process a single spec file into all stores. Thread-safe.
        Supports both .docx and .pdf files (PDFs are converted to DOCX first)."""
        full_path = os.path.join(doc_dir, filename) if not os.path.isabs(filepath) else filepath

        if not force and self._is_already_indexed(full_path):
            self._update_progress(skipped=True)
            with self._progress_lock:
                print(f"  [{self._processed}/{self._total}] SKIP: {filename}")
            return

        start = time.time()

        # PDF → DOCX conversion if needed
        temp_docx_dir = None
        if full_path.lower().endswith('.pdf'):
            try:
                from PdfConverter import convert_pdf_to_docx
                temp_docx_path = convert_pdf_to_docx(full_path)
                temp_docx_dir = os.path.dirname(temp_docx_path)
                processing_path = temp_docx_path
                processing_doc_dir = temp_docx_dir
                processing_filename = os.path.basename(temp_docx_path)
                print(f"  Converted PDF → DOCX: {filename}")
            except Exception as e:
                self._update_progress()
                with self._progress_lock:
                    print(f"  [{self._processed}/{self._total}] FAIL (PDF conversion): {filename} — {e}")
                return
        else:
            processing_path = full_path
            processing_doc_dir = doc_dir
            processing_filename = filename

        # Get thread-local SQLite stores
        structured_db, asn1_store = self._get_thread_stores()

        errors = []

        try:
            # 1. Text chunks → ChromaDB
            try:
                self.db_client.updateDBFromFileList(
                    [processing_filename],
                    metadata_func=addExtraDocumentWideMetadataForContext,
                    doc_dir=processing_doc_dir,
                    requested_chunking_type=RequestedChunkingType.TABLE_AWARE
                )
            except Exception as e:
                errors.append(f"ChromaDB: {e}")

            # 2. Tables → SQLite (IE definitions, cause values)
            try:
                ie_defs = self.table_parser.extract_ie_definitions(processing_path)
                if ie_defs:
                    structured_db.bulk_insert_ie_definitions(ie_defs)

                cause_vals = self.table_parser.extract_cause_values(processing_path)
                if cause_vals:
                    structured_db.bulk_insert_cause_values(cause_vals)

                tables = self.table_parser.extract_tables_from_docx(processing_path)
                for table in tables:
                    structured_db.insert_table(
                        spec_id=table.spec_id, section=table.section,
                        caption=table.caption, headers=table.headers,
                        rows=table.rows, version=table.version,
                        raw_markdown=table.raw_text
                    )
            except Exception as e:
                errors.append(f"Tables: {e}")

            # 3. ASN.1 → SQLite
            try:
                asn1_defs = self.asn1_parser.extract_asn1_from_docx(processing_path)
                if asn1_defs:
                    asn1_store.bulk_insert_definitions(asn1_defs)
            except Exception as e:
                errors.append(f"ASN.1: {e}")
        finally:
            # Clean up temp DOCX
            if temp_docx_dir and os.path.exists(temp_docx_dir):
                shutil.rmtree(temp_docx_dir, ignore_errors=True)

        # Mark as indexed (using original path, not temp)
        if not errors:
            self._mark_indexed(full_path)

        elapsed = time.time() - start
        self._update_progress()
        with self._progress_lock:
            status = f"({len(errors)} errors)" if errors else "OK"
            print(f"  [{self._processed}/{self._total}] {filename} — {elapsed:.1f}s — {status}")
            for err in errors:
                print(f"    ERROR: {err}")

    def index_all(self, root_dir: str = DOC_DIR_PATH, force: bool = False):
        """Index all specs in parallel using ThreadPoolExecutor."""
        # Collect all files
        files = []
        for dirpath, _, filenames in os.walk(root_dir):
            for f in filenames:
                if f.endswith('.docx') or f.endswith('.pdf'):
                    files.append((os.path.join(dirpath, f), dirpath, f))

        self._total = len(files)
        self._processed = 0
        self._skipped = 0

        print(f"{'='*60}")
        print(f"IndexPipeline: {self._total} files, {self.workers} workers")
        if not force:
            print("Incremental mode (use --force to re-index all)")
        print(f"{'='*60}")

        start = time.time()

        if self.workers <= 1:
            # Sequential mode
            for full_path, dirpath, filename in files:
                self.index_spec(filepath=full_path, doc_dir=dirpath, filename=filename, force=force)
        else:
            # Parallel mode
            with ThreadPoolExecutor(max_workers=self.workers) as executor:
                futures = {
                    executor.submit(self.index_spec, full_path, dirpath, filename, force): filename
                    for full_path, dirpath, filename in files
                }
                for future in as_completed(futures):
                    try:
                        future.result()
                    except Exception as e:
                        filename = futures[future]
                        print(f"  FATAL ERROR processing {filename}: {e}")

        elapsed = time.time() - start
        print(f"\n{'='*60}")
        print(f"Indexing complete in {elapsed:.1f}s")
        print(f"  Processed: {self._processed}, Skipped: {self._skipped}")
        print(f"  Structured DB: {self.structured_db.get_stats()}")
        print(f"  ASN.1: {self.asn1_store.get_stats()}")
        print(f"{'='*60}")

    def close(self):
        self.structured_db.close()
        self.asn1_store.close()
        self._tracker_conn.close()


if __name__ == "__main__":
    import sys

    force = "--force" in sys.argv
    workers = DEFAULT_WORKERS

    # Parse --workers N
    for i, arg in enumerate(sys.argv[1:], 1):
        if arg == "--workers" and i + 1 < len(sys.argv):
            try:
                workers = int(sys.argv[i + 1])
            except ValueError:
                pass

    args = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]
    root_dir = args[0] if args else DOC_DIR_PATH

    pipeline = IndexPipeline(workers=workers)
    try:
        pipeline.index_all(root_dir, force=force)
    finally:
        pipeline.close()
