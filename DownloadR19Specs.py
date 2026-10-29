"""
DownloadR19Specs.py

Downloads the latest available 3GPP specification documents for all targeted
protocols and organises them under data/ by protocol.

Release fallback order (most recent first):
  j = Rel-19   i = Rel-18   h = Rel-17

Run:
    python DownloadR19Specs.py

Idempotent: already-downloaded specs are skipped.
Downloads run in parallel (one thread per spec).
O-RAN Alliance specs are excluded (not hosted on 3gpp.org).
"""

import os
import requests
from bs4 import BeautifulSoup
from concurrent.futures import ThreadPoolExecutor, as_completed
from settings import config
from utils import unzipFile

BASE_ARCHIVE = "https://www.3gpp.org/ftp/Specs/archive"
DOC_DIR = config["DOC_DIR"]  # "data"

# ---------------------------------------------------------------------------
# Spec manifest
# Each entry maps a destination subdirectory (relative to DOC_DIR) to a list
# of (spec_no, series) tuples to download there.
# ---------------------------------------------------------------------------
SPEC_MANIFEST = {
    # ── NGAP (gNB ↔ AMF) ───────────────────────────────────────────────────
    "ngap": [
        ("38.410", "38"),  # NG general aspects
        ("38.411", "38"),  # NG layer 1
        ("38.412", "38"),  # NG signalling transport
        ("38.413", "38"),  # NGAP  ← primary
        ("38.414", "38"),  # NG data transport
    ],
    # ── NAS ────────────────────────────────────────────────────────────────
    "nas/5g": [
        ("24.501", "24"),  # 5G NAS (NAS-MM + NAS-SM)  ← primary
        ("24.502", "24"),  # Access via non-3GPP (N1 mode)
        ("24.526", "24"),  # UE policies for 5GS
    ],
    "nas/4g": [
        ("24.301", "24"),  # EPS NAS (4G NAS-MM + NAS-SM)  ← primary
        ("24.008", "24"),  # Mobile radio interface layer 3 (legacy CS/PS)
        ("24.007", "24"),  # Mobile radio interface signalling layer
    ],
    # ── PFCP (SMF ↔ UPF / N4) ──────────────────────────────────────────────
    "pfcp": [
        ("29.244", "29"),  # PFCP  ← primary
        ("29.245", "29"),  # PFCP extensions
    ],
    # ── S1AP (eNB ↔ MME) ───────────────────────────────────────────────────
    "s1ap": [
        ("36.410", "36"),  # S1 general aspects
        ("36.411", "36"),  # S1 layer 1
        ("36.412", "36"),  # S1 signalling transport
        ("36.413", "36"),  # S1AP  ← primary
        ("36.414", "36"),  # S1 data transport
    ],
    # ── DIAMETER ───────────────────────────────────────────────────────────
    "diameter": [
        # EPS/HSS interfaces
        ("29.272", "29"),  # S6a / S6d (MME/SGSN ↔ HSS)  ← primary
        ("29.273", "29"),  # SWm / STa / S6b (EPS AAA)
        ("29.336", "29"),  # HSS related: S13, S13', S14, N33
        # Policy & Charging (PCRF)
        ("29.212", "29"),  # Gx / Gxx
        ("29.213", "29"),  # PCC signalling flows
        ("29.214", "29"),  # Rx
        ("29.215", "29"),  # S9
        ("29.219", "29"),  # SLh
        # IMS / Sh
        ("29.228", "29"),  # Cx / Dx (IMS)
        ("29.229", "29"),  # Cx / Dx Diameter
        ("29.329", "29"),  # Sh
        # Charging (Diameter-based)
        ("32.240", "32"),  # Charging architecture
        ("32.251", "32"),  # PS domain charging
        ("32.260", "32"),  # IMS charging
        ("32.270", "32"),  # MMS charging
        ("32.296", "32"),  # OCS application (Ro)
        ("32.299", "32"),  # Diameter charging apps (Ro/Rf)  ← primary
    ],
    # ── GTPv2-C (SGW / PGW / MME tunnels) ─────────────────────────────────
    "gtp/gtpv2c": [
        ("29.274", "29"),  # GTPv2-C  ← primary
        ("29.276", "29"),  # Optimised Handover Procedures
    ],
    # ── GTPv1-U (user-plane tunnels) ───────────────────────────────────────
    "gtp/gtpv1u": [
        ("29.281", "29"),  # GTPv1-U  ← primary
        ("29.060", "29"),  # GTPv1 legacy control
    ],
    # ── F1AP (gNB-CU ↔ gNB-DU) ────────────────────────────────────────────
    "f1ap": [
        ("38.470", "38"),  # F1 general aspects
        ("38.471", "38"),  # F1 layer 1
        ("38.472", "38"),  # F1 signalling transport
        ("38.473", "38"),  # F1AP  ← primary
        ("38.474", "38"),  # F1 data transport
    ],
    # ── XnAP (gNB ↔ gNB) ──────────────────────────────────────────────────
    "xnap": [
        ("38.420", "38"),  # Xn general aspects
        ("38.421", "38"),  # Xn layer 1
        ("38.422", "38"),  # Xn signalling transport
        ("38.423", "38"),  # XnAP  ← primary
        ("38.424", "38"),  # Xn data transport
        ("38.425", "38"),  # NR user plane protocol
    ],
    # ── Full RAN — Architecture ────────────────────────────────────────────
    "ran/architecture": [
        ("37.340", "37"),  # Multi-connectivity / MRDC / EN-DC
        ("38.300", "38"),  # NR overall description
        ("38.401", "38"),  # NG-RAN architecture
        ("36.300", "36"),  # E-UTRAN overall description
        ("36.401", "36"),  # E-UTRAN architecture
    ],
    # ── Full RAN — NR Physical Layer ───────────────────────────────────────
    "ran/nr/physical": [
        ("38.201", "38"),  # Physical layer general description
        ("38.202", "38"),  # Services provided by physical layer
        ("38.211", "38"),  # Physical channels and modulation
        ("38.212", "38"),  # Multiplexing and channel coding
        ("38.213", "38"),  # Physical layer procedures for control
        ("38.214", "38"),  # Physical layer procedures for data
        ("38.215", "38"),  # Physical layer measurements
    ],
    # ── Full RAN — NR RRM ──────────────────────────────────────────────────
    "ran/nr/rrm": [
        ("38.133", "38"),  # Requirements for RRM
        ("38.304", "38"),  # UE procedures in idle/inactive mode
    ],
    # ── Full RAN — NR Layer 2 ──────────────────────────────────────────────
    "ran/nr/layer2": [
        ("38.321", "38"),  # MAC
        ("38.322", "38"),  # RLC
        ("38.323", "38"),  # PDCP
        ("38.324", "38"),  # SDAP
        ("38.340", "38"),  # BAP (Backhaul Adaptation Protocol)
    ],
    # ── Full RAN — NR RRC ──────────────────────────────────────────────────
    "ran/nr/rrc": [
        ("38.331", "38"),  # NR RRC  ← primary
    ],
    # ── Full RAN — E1 Interface (CU-CP ↔ CU-UP) ───────────────────────────
    "ran/interfaces/e1": [
        ("38.460", "38"),  # E1 general aspects
        ("38.461", "38"),  # E1 layer 1
        ("38.462", "38"),  # E1 signalling transport
        ("38.463", "38"),  # E1AP
    ],
    # ── Full RAN — LTE Physical Layer ─────────────────────────────────────
    "ran/lte/physical": [
        ("36.201", "36"),  # Physical layer general description
        ("36.211", "36"),  # Physical channels and modulation
        ("36.212", "36"),  # Multiplexing and channel coding
        ("36.213", "36"),  # Physical layer procedures
        ("36.214", "36"),  # Physical layer measurements
    ],
    # ── Full RAN — LTE Layer 2 ─────────────────────────────────────────────
    "ran/lte/layer2": [
        ("36.321", "36"),  # MAC
        ("36.322", "36"),  # RLC
        ("36.323", "36"),  # PDCP
    ],
    # ── Full RAN — LTE RRC ────────────────────────────────────────────────
    "ran/lte/rrc": [
        ("36.331", "36"),  # LTE RRC  ← primary
    ],
    # ── Full RAN — X2 Interface (eNB ↔ eNB) ──────────────────────────────
    "ran/interfaces/x2": [
        ("36.420", "36"),  # X2 general aspects
        ("36.421", "36"),  # X2 layer 1
        ("36.422", "36"),  # X2 signalling transport
        ("36.423", "36"),  # X2AP
        ("36.424", "36"),  # X2 data transport
        ("36.425", "36"),  # X2 user plane protocol
    ],
}


# ---------------------------------------------------------------------------
# Core helpers
# ---------------------------------------------------------------------------

def get_latest_link(spec_no: str, series: str) -> str | None:
    """Return the URL of the most recent Release-19 (j-series) zip for *spec_no*.
    Falls back to Release-18 (i-series) if no j-series file exists yet.
    Returns None if neither release is found.
    """
    spec_nodot = spec_no.replace(".", "")
    dir_url = f"{BASE_ARCHIVE}/{series}_series/{spec_no}/"
    try:
        resp = requests.get(dir_url, params={"sortby": "daterev"}, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  WARN  {spec_no}: could not fetch directory listing — {exc}")
        return None

    soup = BeautifulSoup(resp.content, "html.parser")
    hrefs = [a["href"] for a in soup.find_all("a", href=True) if a.get("href")]

    for release_char in ("j", "i", "h"):     # prefer Rel-19, fallback Rel-18, then Rel-17
        matches = [
            h for h in hrefs
            if os.path.basename(h).lower().startswith(f"{spec_nodot}-{release_char}") and h.lower().endswith(".zip")
        ]
        if matches:
            return matches[0]     # full URL already; first entry = most recent with daterev sort

    return None


def download_spec(spec_no: str, series: str, dest_subdir: str) -> bool:
    """Download and extract *spec_no* into *data/{dest_subdir}/*.
    Returns True on success, False on skip or error.
    """
    dest_dir = os.path.join(DOC_DIR, dest_subdir)
    os.makedirs(dest_dir, exist_ok=True)

    link = get_latest_link(spec_no, series)
    if not link:
        print(f"  SKIP  {spec_no}: no Rel-19 or Rel-18 file found")
        return False

    filename = link.split("/")[-1]
    zip_path  = os.path.join(dest_dir, filename)

    # Idempotency check — if any .docx whose name contains the spec number exists, skip
    spec_nodot = spec_no.replace(".", "")
    existing = [f for f in os.listdir(dest_dir) if spec_nodot.lower() in f.lower() and f.endswith(".docx")]
    if existing:
        print(f"  SKIP  {spec_no}: already present ({existing[0]})")
        return False

    print(f"  GET   {spec_no} ← {link}")
    try:
        resp = requests.get(link, timeout=120)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  ERROR {spec_no}: download failed — {exc}")
        return False

    with open(zip_path, "wb") as fh:
        fh.write(resp.content)

    try:
        unzipFile(zip_path, dest_dir)      # extracts and removes the zip
    except Exception as exc:
        print(f"  ERROR {spec_no}: unzip failed — {exc}")
        # Remove the broken zip if it still exists
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return False

    print(f"  OK    {spec_no} → {dest_dir}/")
    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

MAX_WORKERS = 10  # concurrent download threads


def main():
    # Flatten manifest into a single list of (spec_no, series, dest_subdir) tasks
    tasks = [
        (spec_no, series, protocol_dir)
        for protocol_dir, spec_list in SPEC_MANIFEST.items()
        for spec_no, series in spec_list
    ]
    total = len(tasks)
    done = skipped = failed = 0

    print(f"Downloading {total} specs with up to {MAX_WORKERS} parallel workers…\n")

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {
            executor.submit(download_spec, spec_no, series, dest_subdir): (spec_no, dest_subdir)
            for spec_no, series, dest_subdir in tasks
        }
        for future in as_completed(futures):
            spec_no, dest_subdir = futures[future]
            try:
                result = future.result()
            except Exception as exc:
                print(f"  ERROR {spec_no}: unhandled exception — {exc}")
                failed += 1
                continue

            if result:
                done += 1
            else:
                # Distinguish already-present (skip) from not-found/error (failed)
                dest_dir = os.path.join(DOC_DIR, dest_subdir)
                spec_nodot = spec_no.replace(".", "")
                if os.path.isdir(dest_dir) and any(
                    spec_nodot.lower() in f.lower() for f in os.listdir(dest_dir)
                ):
                    skipped += 1
                else:
                    failed += 1

    print(f"\n{'='*60}")
    print(f"Total specs : {total}")
    print(f"Downloaded  : {done}")
    print(f"Skipped     : {skipped}  (already present)")
    print(f"Failed      : {failed}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
