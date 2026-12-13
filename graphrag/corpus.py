"""
Frozen Release 18 corpus (abstract, section 4 "Specification Version Control").

One pinned version per specification. Every file is recorded with its SHA-256
in ``graphrag_store/corpus_manifest.json`` at index time so experiments can be
reproduced and a silently swapped PDF is detected.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, asdict

from graphrag import config


@dataclass(frozen=True)
class SpecEntry:
    spec: str          # "24.501"
    version: str       # "18.14.0"
    role: str          # primary | cross-referenced
    title: str
    rel_path: str      # relative to CORPUS_DIR

    @property
    def label(self) -> str:
        return f"TS {self.spec} v{self.version}"


CORPUS: list[SpecEntry] = [
    SpecEntry("24.501", "18.14.0", "primary", "Non-Access-Stratum (NAS) protocol for 5GS; Stage 3",
              "nas/5g/24501-ie0.pdf"),
    SpecEntry("23.502", "18.9.0", "primary", "Procedures for the 5G System (5GS); Stage 2",
              "core/procedures/23502-i90.pdf"),
    SpecEntry("33.501", "18.9.0", "primary", "Security architecture and procedures for 5G System",
              "security/33501-i90.pdf"),
    SpecEntry("23.501", "18.7.0", "cross-referenced", "System architecture for the 5G System (5GS); Stage 2",
              "core/architecture/23501-i70.pdf"),
    SpecEntry("23.003", "18.5.0", "cross-referenced", "Numbering, addressing and identification",
              "core/identifiers/23003-i50.pdf"),
    SpecEntry("24.008", "18.5.0", "cross-referenced", "Mobile radio interface Layer 3; Core network protocols; Stage 3",
              "nas/4g/24008-i50.pdf"),
    SpecEntry("38.331", "18.3.0", "cross-referenced", "NR; Radio Resource Control (RRC); Protocol specification",
              "ran/nr/rrc/38331-i30.pdf"),
]

CORPUS_BY_SPEC: dict[str, SpecEntry] = {e.spec: e for e in CORPUS}
RELEASE = "18"


def in_corpus(spec: str | None) -> bool:
    return spec in CORPUS_BY_SPEC


def spec_path(entry: SpecEntry, corpus_dir: str | None = None) -> str:
    return os.path.join(corpus_dir or config.path("CORPUS_DIR"), entry.rel_path)


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_manifest(corpus_dir: str | None = None, parsed_versions: dict[str, str] | None = None) -> str:
    """Record path, size and hash of every corpus file. Returns the manifest path.

    ``parsed_versions`` maps spec -> version string read from the PDF itself;
    a mismatch with the pinned version is recorded and reported.
    """
    rows = []
    for e in CORPUS:
        p = spec_path(e, corpus_dir)
        row = {**asdict(e), "exists": os.path.exists(p)}
        if row["exists"]:
            row["sha256"] = sha256(p)
            row["bytes"] = os.path.getsize(p)
        if parsed_versions and e.spec in parsed_versions:
            row["parsed_version"] = parsed_versions[e.spec]
            row["version_ok"] = parsed_versions[e.spec] == e.version
        rows.append(row)
    out = config.store_file("corpus_manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump({"release": RELEASE, "specs": rows}, f, indent=2)
    return out
