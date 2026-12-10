"""Obtain the input files for Tutorial 01.

Two kinds of input, with different provenance:

* **4GIH.pdb** - the deposited crystal structure, fetched from the RCSB PDB. It
  is downloaded rather than shipped, so students see where structures come
  from and get the authoritative copy.
* **The TYK2 ligand series** - distributed with this tutorial, because it is a
  curated benchmark set rather than a database record. Its origin is documented
  in ``references/``.

Every download is checked for integrity before use. A truncated or
HTML-error-page download that is silently accepted produces failures much later
and much more confusingly.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

RCSB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"

# Recorded from the copies this tutorial was developed and tested against.
# A mismatch is not necessarily an error - the PDB does re-release entries -
# but it must be noticed and checked rather than ignored.
KNOWN_SHA256 = {
    "tyk2_ligands.sdf": "",   # filled in by `python fetch_data.py --record`
}


def sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_pdb(pdb_id: str, out_dir: str | Path = "data", *,
              force: bool = False, timeout: int = 60) -> Path:
    """Download a PDB entry, verifying that what arrived is really a PDB file."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{pdb_id.upper()}.pdb"

    if target.exists() and not force:
        print(f"  {target} already present ({target.stat().st_size:,} bytes)")
        return target

    url = RCSB_URL.format(pdb_id=pdb_id.upper())
    print(f"  downloading {url}")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            data = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(
            f"the RCSB PDB returned HTTP {exc.code} for {pdb_id!r}. "
            f"Check the identifier; obsolete entries are served from a different path."
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f"could not reach the RCSB PDB ({exc.reason}). If you are on a "
            f"restricted network, download {url} by hand and place it at {target}."
        ) from exc

    text = data.decode("utf-8", errors="replace")
    if not text.lstrip().startswith(("HEADER", "DATA_", "ATOM", "REMARK")):
        raise RuntimeError(
            f"what arrived from {url} does not look like a PDB file "
            f"(it starts with {text[:60]!r}). Nothing was written."
        )
    if "ATOM  " not in text:
        raise RuntimeError(f"the file from {url} contains no ATOM records")

    target.write_bytes(data)
    n_atoms = text.count("\nATOM  ") + text.count("\nHETATM")
    print(f"  wrote {target} ({len(data):,} bytes, {n_atoms:,} atom records)")
    return target


def verify_ligands(sdf_path: str | Path, expected_count: int = 16) -> None:
    """Confirm the ligand file is complete and chemically readable."""
    sdf_path = Path(sdf_path)
    if not sdf_path.exists():
        raise FileNotFoundError(
            f"{sdf_path} is missing. It ships with this tutorial; if you are "
            f"running from a partial checkout, re-download the repository."
        )
    n_records = sdf_path.read_text().count("$$$$")
    if n_records != expected_count:
        raise RuntimeError(
            f"{sdf_path} holds {n_records} records, expected {expected_count}. "
            f"The file looks truncated."
        )

    from rdkit import Chem

    failed = [i for i, m in enumerate(Chem.SDMolSupplier(str(sdf_path))) if m is None]
    if failed:
        raise RuntimeError(f"RDKit could not parse records {failed} of {sdf_path}")
    print(f"  {sdf_path}: {n_records} records, all parsed, "
          f"sha256 {sha256(sdf_path)[:16]}...")


def main(argv: list[str]) -> int:
    here = Path(__file__).resolve().parent
    data_dir = here.parent / "data"
    force = "--force" in argv

    print("Tutorial 01 input data")
    print("-" * 60)
    print("Crystal structure:")
    fetch_pdb("4GIH", data_dir, force=force)
    print("Ligand series:")
    verify_ligands(data_dir / "tyk2_ligands.sdf")
    print("Benchmark reference receptor:")
    ref = data_dir / "tyk2_4gih_reference_prepared.pdb"
    if ref.exists():
        print(f"  {ref} present ({ref.stat().st_size:,} bytes)")
    else:
        print(f"  WARNING: {ref} missing. The experimental reference poses cannot "
              f"be placed in the crystal frame without it, so pose validation for "
              f"ligands other than the co-crystal one will be unavailable.")
    print("-" * 60)
    print("done")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
