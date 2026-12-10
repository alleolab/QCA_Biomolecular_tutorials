"""Prepare the 4GIH protein and its crystallographic waters for pdb2gmx.

Decisions made here, and why
----------------------------

**The crystallisation-construct substitutions are reverted to wild type.**
PDB 4GIH carries seven substitutions that exist to make the protein
crystallise, not because TYK2 has them: C936A and C1142A remove free
cysteines, Q969A/E971A/K972A form a contiguous alanine patch (surface-entropy
reduction), plus D1023N and Q1177R. Verified residue by residue against
UniProt P29597, the deposited structure matches the wild-type sequence at
281 of 288 modelled positions and the course's prepared reference at 288 of
288. We restore the wild-type side chains, taking their coordinates from that
prepared reference so the tutorial reproduces its source material rather than
inventing a third answer, and placing each by a local backbone superposition.
Pass `--keep-construct` to simulate 4GIH as deposited instead.

**All crystallographic waters are kept, except any that a restored side chain
sits on.** This is the opposite of the
choice Tutorial 01 made for docking, and deliberately so. Docking needs a
rigid receptor, so each retained water is a permanent fixture of the pocket
and keeping a loosely bound one biases the result. Molecular dynamics has no
such problem: water is explicit and mobile, so a crystallographic water that
was merely ordered bulk solvent simply diffuses away during equilibration,
while one that is genuinely structural stays put. Starting from the observed
positions is therefore strictly better information than letting `gmx solvate`
guess - and whether a water stays is itself a result worth measuring.

**Alternate conformations are resolved by occupancy, and the flag is cleared.**
Only GLN1102 is affected (occupancies 0.39 / 0.61). Leaving the altloc letter
in column 17 makes downstream tools treat the ambiguity as unresolved.

**Histidine tautomers are taken from a pKa calculation, not from the
default.** PROPKA at pH 7.4 predicts every one of the thirteen histidines to
be neutral (pKa 5.16 to 6.80), and the hydrogen-bond optimisation picks the
delta tautomer for ten of them and epsilon for three. The script emits the
answer sequence for `pdb2gmx -his` so the choice is explicit and recorded
rather than implicit in a default.

**Termini are capped as neutral.** Residues 890 and 1177 are not the real ends
of TYK2; the construct was truncated there, and the missing 882-889 and
1178-1183 are an expression-tag remnant and a His6 purification tag. Putting a
charged ammonium and carboxylate at an artificial cut would add two charges
that the real protein does not have. Both sites are 22 and 28 Angstrom from
the binding site, so this is a small effect - but it costs nothing to get
right.

**The ligand is not included here.** It is parameterised separately by
prepare_ligand.py and merged by merge_topology.py, because pdb2gmx only knows
about residues in the force field's library.

Usage
-----
    python scripts/prepare_protein.py --outdir topology/system
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TUTORIAL = Path(__file__).resolve().parent.parent
TUTORIAL_01 = TUTORIAL.parent / "Tutorial_01_Docking"

# Histidine tautomers from PROPKA (pH 7.4) plus pdb2pqr's hydrogen-bond
# optimisation. pdb2gmx -his asks about each histidine in residue order and
# accepts 0 = HID (delta), 1 = HIE (epsilon), 2 = HIP (protonated, +1).
HISTIDINE_STATES: dict[int, str] = {
    893: "HID", 907: "HID", 940: "HID", 956: "HID", 958: "HID", 993: "HID",
    1015: "HIE", 1018: "HID", 1021: "HIE", 1052: "HID", 1097: "HIE",
    1146: "HID", 1173: "HID",
}
PDB2GMX_HIS_CODE = {"HID": "0", "HIE": "1", "HIP": "2"}

# pdb2gmx -ter answers for amber14sb: neutral termini at an artificial cut.
TERMINI_ANSWERS = ["NH2", "COOH"]


# The seven positions where PDB 4GIH departs from the wild-type sequence
# (UniProt P29597, verified residue by residue: the crystal matches it at
# 281/288 modelled positions and the workshop's prepared structure at 288/288).
#
# These are crystallisation-construct substitutions, not biology:
#   C936A, C1142A      remove free cysteines, which otherwise scramble
#                      disulfides and promote aggregation during expression
#   Q969A, E971A, K972A  a contiguous alanine patch - textbook surface-entropy
#                      reduction, used to coax a protein into a lattice
#   D1023N             aspartate to asparagine
#   Q1177R             at the last modelled residue
#
# All seven lie outside the ATP pocket, which Tutorial 01 verified. We revert
# them anyway, for two reasons: the reference material the students work from
# reverts them, so our tutorial should reproduce it; and the object of study is
# TYK2, not the construct used to crystallise it.
ENGINEERED_SUBSTITUTIONS: dict[int, tuple[str, str]] = {
    936: ("ALA", "CYS"),
    969: ("ALA", "GLN"),
    971: ("ALA", "GLU"),
    972: ("ALA", "LYS"),
    1023: ("ASN", "ASP"),
    1142: ("ALA", "CYS"),
    1177: ("ARG", "GLN"),
}

# Backbone atoms are kept from the crystal; only these are transplanted.
_BACKBONE = {"N", "CA", "C", "O", "OXT"}



WATER_DISPLACEMENT_CUTOFF = 2.4   # Angstrom; the same cutoff Tutorial 01 used
                                  # to call a water-ligand contact a clash



# Heavy-atom count of each amino acid, used to prove a restored residue is
# complete. Counting is the only check that would have caught the adjacent
# -residue bug: a sequence comparison reads CA atoms only, so a residue
# missing its entire side chain still looks like the right residue.
HEAVY_ATOM_COUNTS = {
    "ALA": 5, "ARG": 11, "ASN": 8, "ASP": 8, "CYS": 6, "GLN": 9, "GLU": 9,
    "GLY": 4, "HIS": 10, "ILE": 8, "LEU": 8, "LYS": 9, "MET": 8, "PHE": 11,
    "PRO": 7, "SER": 6, "THR": 7, "TRP": 14, "TYR": 12, "VAL": 7,
}


def _assert_residues_complete(pdb: Path, *, chain: str) -> None:
    """Every restored residue must have all the heavy atoms its type requires."""
    sys.path.insert(0, str(TUTORIAL_01 / "scripts"))
    import structures as st

    seen: dict[int, set[str]] = {}
    names: dict[int, str] = {}
    for atom in st.parse_pdb(pdb):
        if atom.record != "ATOM" or atom.resname == "HOH" or atom.element == "H":
            continue
        if atom.resseq not in ENGINEERED_SUBSTITUTIONS:
            continue
        seen.setdefault(atom.resseq, set()).add(atom.name)
        names[atom.resseq] = atom.resname

    problems = []
    for resseq, (_, wild) in ENGINEERED_SUBSTITUTIONS.items():
        found = seen.get(resseq, set())
        expected = HEAVY_ATOM_COUNTS[wild]
        if names.get(resseq) != wild:
            problems.append(
                f"{resseq}: residue is named {names.get(resseq)}, expected {wild}")
        elif len(found) != expected:
            problems.append(
                f"{wild}{resseq}: {len(found)} heavy atoms, expected {expected} "
                f"(have {sorted(found)})")
    if problems:
        raise ValueError(
            "a restored residue is incomplete, so pdb2gmx would fail with "
            "'atom ... not found in the input file':\n  "
            + "\n  ".join(problems)
        )


def _waters_displaced_by(crystal_pdb: Path, reverted: dict[int, list[str]], *,
                         chain: str, cutoff: float) -> dict[int, dict]:
    """Which crystallographic waters overlap a restored side chain."""
    sys.path.insert(0, str(TUTORIAL_01 / "scripts"))
    import numpy as np
    import structures as st

    if not reverted:
        return {}

    new_atoms = []
    for resseq, lines in reverted.items():
        wild = ENGINEERED_SUBSTITUTIONS[resseq][1]
        for line in lines:
            new_atoms.append((
                resseq, wild, line[12:16].strip(),
                np.array([float(line[30:38]), float(line[38:46]),
                          float(line[46:54])]),
            ))

    waters = [a for a in st.parse_pdb(crystal_pdb)
              if a.resname == "HOH" and a.chain == chain and a.element != "H"]
    displaced: dict[int, dict] = {}
    for water in waters:
        xyz = np.array(water.xyz)
        for resseq, wild, name, pos in new_atoms:
            distance = float(np.linalg.norm(xyz - pos))
            if distance < cutoff:
                current = displaced.get(water.resseq)
                if current is None or distance < current["distance"]:
                    displaced[water.resseq] = {
                        "resseq": water.resseq,
                        "distance": round(distance, 2),
                        "against": f"{wild}{resseq}:{name}",
                    }
    return displaced


def revert_engineered_mutations(crystal_pdb: Path, wildtype_pdb: Path, *,
                                chain: str = "A") -> dict:
    """Restore the wild-type side chains, taken from the reference structure.

    The crystal has alanine where the protein has cysteine, glutamine,
    glutamate and lysine, so the missing side-chain atoms were never observed
    and have to come from somewhere. Rather than model them independently, we
    transplant them from the prepared reference structure the course material
    already distributes - so the tutorial reproduces its source instead of
    inventing a third answer.

    Each side chain is placed by superimposing that residue's **own backbone**
    (N, CA, C) from the reference onto the crystal's, not by using the global
    alignment between the two files. A global fit is excellent overall
    (0.178 Angstrom over 281 CA atoms) but a side chain is a local object: a
    local fit puts it in the right place relative to its own backbone, which is
    what determines whether it clashes with its neighbours.

    The crystal backbone is kept untouched, so the experimentally observed
    coordinates survive wherever they exist.
    """
    sys.path.insert(0, str(TUTORIAL_01 / "scripts"))
    import numpy as np
    import structures as st

    crystal = st.parse_pdb(crystal_pdb)
    wildtype = st.parse_pdb(wildtype_pdb)

    def residue_atoms(atoms, resseq, want_chain=None):
        return [a for a in atoms
                if a.resseq == resseq and a.record == "ATOM"
                and (want_chain is None or a.chain == want_chain)]

    replacements: dict[int, list[str]] = {}
    report: list[dict] = []

    for resseq, (mutant, wild) in ENGINEERED_SUBSTITUTIONS.items():
        crystal_res = residue_atoms(crystal, resseq, chain)
        wild_res = residue_atoms(wildtype, resseq)
        if not crystal_res or not wild_res:
            raise ValueError(
                f"residue {resseq} missing from one of the structures "
                f"(crystal: {len(crystal_res)} atoms, "
                f"reference: {len(wild_res)} atoms)"
            )
        found_mutant = crystal_res[0].resname
        found_wild = wild_res[0].resname
        if found_mutant != mutant or found_wild != wild:
            raise ValueError(
                f"position {resseq}: expected {mutant} in the crystal and "
                f"{wild} in the reference, found {found_mutant} and "
                f"{found_wild}. The structures are not the ones this script "
                f"was written for; re-verify against UniProt before trusting "
                f"any of it."
            )

        # Local superposition on this residue's backbone.
        pairs = [(a, b) for name in ("N", "CA", "C")
                 for a in wild_res if a.name == name
                 for b in crystal_res if b.name == name]
        if len(pairs) != 3:
            raise ValueError(f"residue {resseq}: incomplete backbone")
        source = np.array([a.xyz for a, _ in pairs])
        target = np.array([b.xyz for _, b in pairs])
        transform = st.kabsch(source, target)

        lines: list[str] = []
        for atom in wild_res:
            if atom.name in _BACKBONE or atom.element == "H":
                continue
            x, y, z = transform.apply(np.array([atom.xyz]))[0]
            line = atom.line.rstrip("\r\n")
            lines.append(
                f"{line[:17]}{wild:>3}{line[20:21]}{chain}{line[22:30]}"
                f"{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}"
            )
        replacements[resseq] = lines
        report.append({
            "resseq": resseq, "from": mutant, "to": wild,
            "backbone_fit_rmsd": round(transform.rmsd, 3),
            "atoms_transplanted": len(lines),
        })

    return {"replacements": replacements, "report": report}


def check_reverted_structure(pdb: Path, *, clash_cutoff: float = 2.2) -> dict:
    """Make sure the transplanted side chains did not land on something.

    A side chain modelled into coordinates it was not refined against can
    overlap a neighbour or, worse, one of the crystallographic waters we went
    to the trouble of keeping. Minimisation would push it out, but a severe
    overlap is better caught here than diagnosed later from a strange energy.

    Reverting C936A and C1142A also puts two free cysteines back into the
    protein, so this reports the sulfur-sulfur distance: if they were close
    enough to form a disulfide, pdb2gmx would need to be told about it, and
    the simulation would be of a different molecule than we intended.
    """
    sys.path.insert(0, str(TUTORIAL_01 / "scripts"))
    import numpy as np
    import structures as st

    atoms = st.parse_pdb(pdb)
    reverted_positions = set(ENGINEERED_SUBSTITUTIONS)

    new = [a for a in atoms
           if a.resseq in reverted_positions and a.name not in _BACKBONE
           and a.resname != "HOH" and a.element != "H"]
    others = [a for a in atoms
              if a.element != "H"
              and not (a.resseq in reverted_positions and a.name not in _BACKBONE
                       and a.resname != "HOH")]
    if not new:
        return {"clashes": [], "n_transplanted": 0, "disulfides": [],
                "min_distance": None}

    new_xyz = np.array([a.xyz for a in new])
    other_xyz = np.array([a.xyz for a in others])
    distances = np.linalg.norm(
        new_xyz[:, None, :] - other_xyz[None, :, :], axis=2)

    # Exclude pairs within the same residue: the closest of those is the
    # CA-CB bond the transplant deliberately creates, around 1.5 A, which
    # would otherwise dominate every distance reported here.
    same_residue = np.array([[a.resseq == b.resseq for b in others]
                             for a in new])
    inter = np.where(same_residue, np.inf, distances)

    clashes = []
    for i, j in zip(*np.where(inter < clash_cutoff)):
        a, b = new[i], others[j]
        clashes.append({
            "atom": f"{a.resname}{a.resseq}:{a.name}",
            "against": f"{b.resname}{b.resseq}:{b.name}",
            "distance": round(float(distances[i, j]), 2),
            "is_water": b.resname == "HOH",
        })

    # The two restored cysteines.
    sulfurs = {a.resseq: np.array(a.xyz) for a in atoms
               if a.resname == "CYS" and a.name == "SG"}
    disulfides = []
    keys = sorted(sulfurs)
    for i, first in enumerate(keys):
        for second in keys[i + 1:]:
            d = float(np.linalg.norm(sulfurs[first] - sulfurs[second]))
            if d < 4.0:
                disulfides.append({"pair": (first, second),
                                   "sg_sg_distance": round(d, 2),
                                   "is_disulfide": d < 2.5})

    return {"clashes": sorted(clashes, key=lambda c: c["distance"]),
            "n_transplanted": len(new),
            "min_distance": round(float(inter.min()), 2),
            "min_distance_note": "closest contact to another residue; "
                                 "bonds within the restored residue excluded",
            "disulfides": disulfides,
            "n_cysteines": len(sulfurs)}


def prepare(crystal: Path, outdir: Path, *, chain: str = "A",
            wildtype_reference: Path | None = None,
            revert_mutations: bool = True) -> dict:
    sys.path.insert(0, str(TUTORIAL_01 / "scripts"))
    import structures as st

    atoms = st.parse_pdb(crystal)

    # Resolve alternate conformations by occupancy, keeping file order.
    best: dict[tuple[str, str], tuple[float, object]] = {}
    order: list[tuple[str, str]] = []
    for atom in atoms:
        if atom.chain != chain:
            continue
        if atom.record == "HETATM" and atom.resname != "HOH":
            continue  # 4GIH has no cofactors or metals; the ligand is separate
        key = (f"{atom.resseq}{atom.icode}", atom.name)
        if key not in best:
            order.append(key)
        if key not in best or atom.occupancy > best[key][0]:
            best[key] = (atom.occupancy, atom)

    # Wild-type side chains for the engineered positions, if we are reverting.
    reverted: dict[int, list[str]] = {}
    mutation_report: list[dict] = []
    displaced_waters: dict[int, dict] = {}
    if revert_mutations:
        reference = wildtype_reference or (
            TUTORIAL_01 / "data" / "tyk2_4gih_reference_prepared.pdb")
        if not Path(reference).exists():
            raise FileNotFoundError(
                f"{reference} is needed to supply the wild-type side chains. "
                f"Pass revert_mutations=False to simulate the construct as "
                f"deposited instead."
            )
        result = revert_engineered_mutations(crystal, Path(reference),
                                             chain=chain)
        reverted = result["replacements"]
        mutation_report = result["report"]

        # A water position and a protein side chain cannot both be occupied.
        # Where a restored wild-type side chain lands on a crystallographic
        # water, the side chain wins: it is part of the protein we mean to
        # study, whereas a surface water is freely exchangeable and gmx solvate
        # will re-hydrate the region in the next step. Every water dropped this
        # way is recorded, because silently discarding experimental data is not
        # acceptable even when the reasoning is sound.
        displaced_waters = _waters_displaced_by(
            crystal, reverted, chain=chain,
            cutoff=WATER_DISPLACEMENT_CUTOFF)

    protein_lines: list[str] = []
    water_lines: list[str] = []
    altloc_resolved: dict[str, str] = {}
    pending_sidechain: int | None = None

    def flush_sidechain() -> None:
        """Emit a transplanted side chain once its backbone has been written."""
        nonlocal pending_sidechain
        if pending_sidechain is not None:
            protein_lines.extend(l + "\n" for l in reverted[pending_sidechain])
            pending_sidechain = None

    previous_residue: tuple[int, str] | None = None
    for key in order:
        atom = best[key][1]
        # Flush on EVERY residue boundary, not only when the next residue is
        # an ordinary one. Residues 971 and 972 are adjacent and both reverted:
        # keying the flush on "the next residue is not reverted" silently
        # dropped 971's whole side chain, and pdb2gmx then failed with
        # "atom CB ... not found in the input file".
        residue_id = (atom.resseq, atom.resname)
        if previous_residue is not None and residue_id != previous_residue:
            flush_sidechain()
        previous_residue = residue_id

        if atom.resseq in reverted and atom.resname != "HOH":
            if atom.name not in _BACKBONE:
                # Drop the construct's truncated side chain; the wild-type one
                # replaces it.
                continue
            pending_sidechain = atom.resseq
        # structures.parse_pdb keeps the record without its line terminator, so
        # add one: pdb2gmx reads the file with a 4096-character line buffer and
        # a newline-free PDB arrives as one enormous line.
        line = atom.line.rstrip("\r\n")
        if atom.altloc:
            # One entry per residue, not per atom.
            altloc_resolved[f"{atom.resname}{atom.resseq}"] = (
                f"{atom.altloc} ({atom.occupancy:.2f})")
        line = line[:16] + " " + line[17:]      # clear the altloc column
        if atom.resseq in reverted and atom.resname != "HOH":
            # The backbone is kept from the crystal but must now carry the
            # wild-type residue name, or pdb2gmx sees an alanine backbone with
            # a cysteine side chain attached and refuses the residue.
            wild = ENGINEERED_SUBSTITUTIONS[atom.resseq][1]
            line = line[:17] + f"{wild:>3}" + line[20:]
        if atom.resname == "HOH":
            flush_sidechain()
            if atom.resseq in displaced_waters:
                continue
            water_lines.append("ATOM  " + line[6:] + "\n")
        else:
            protein_lines.append(line + "\n")
    flush_sidechain()

    outdir.mkdir(parents=True, exist_ok=True)
    out_pdb = outdir / "protein_waters.pdb"
    header = (
        "REMARK   4GIH chain A, altlocs resolved by occupancy, "
        "all crystallographic waters retained\n"
    )
    if mutation_report:
        header += (
            "REMARK   crystallisation-construct substitutions reverted to the\n"
            "REMARK   wild-type sequence (UniProt P29597): "
            + ", ".join(f"{m['from']}{m['resseq']}{m['to']}"
                        for m in mutation_report) + "\n"
        )
    if displaced_waters:
        header += (
            "REMARK   crystallographic waters displaced by a restored side\n"
            "REMARK   chain and therefore removed: "
            + ", ".join(f"HOH{w['resseq']} ({w['distance']} A from "
                        f"{w['against']})"
                        for w in displaced_waters.values()) + "\n"
        )
    out_pdb.write_text(
        header + "".join(protein_lines) + "TER\n"
        + "".join(water_lines) + "END\n"
    )

    residues = sorted({a.resseq for a in atoms
                       if a.chain == chain and a.record == "ATOM"})
    gaps = [(a, b) for a, b in zip(residues, residues[1:]) if b != a + 1]

    histidines = sorted(
        {a.resseq for a in atoms
         if a.chain == chain and a.resname == "HIS" and a.name == "CA"})
    unknown = [h for h in histidines if h not in HISTIDINE_STATES]
    if unknown:
        raise ValueError(
            f"histidines {unknown} have no recorded protonation state. "
            f"Re-run the pKa calculation (see the module docstring) rather "
            f"than letting pdb2gmx pick a default."
        )

    if mutation_report:
        _assert_residues_complete(out_pdb, chain=chain)
    checks = check_reverted_structure(out_pdb) if mutation_report else {}
    if checks.get("clashes"):
        worst = checks["clashes"][0]
        raise ValueError(
            f"a transplanted side chain overlaps something: {worst['atom']} is "
            f"{worst['distance']} A from {worst['against']}"
            f"{' (a crystallographic water)' if worst['is_water'] else ''}. "
            f"{len(checks['clashes'])} contacts below the cutoff. Inspect "
            f"{out_pdb} before going further - minimisation can hide this but "
            f"should not be asked to."
        )
    real_disulfides = [d for d in checks.get("disulfides", []) if d["is_disulfide"]]
    if real_disulfides:
        raise ValueError(
            f"restoring the cysteines created a disulfide: {real_disulfides}. "
            f"pdb2gmx must be told about it explicitly (-ss) or the simulated "
            f"molecule is not the one intended."
        )

    his_answers = [PDB2GMX_HIS_CODE[HISTIDINE_STATES[h]] for h in histidines]
    (outdir / "his_answers.txt").write_text("\n".join(his_answers) + "\n")
    (outdir / "ter_answers.txt").write_text("\n".join(TERMINI_ANSWERS) + "\n")

    info = {
        "pdb": str(out_pdb),
        "chain": chain,
        "n_protein_atoms": len(protein_lines),
        "n_waters": len(water_lines),
        "residue_range": [residues[0], residues[-1]],
        "n_residues": len(residues),
        "internal_gaps": gaps,
        "altloc_resolved": [f"{res} {sel}" for res, sel in
                            sorted(altloc_resolved.items())],
        "reverted_substitutions": mutation_report,
        "displaced_waters": list(displaced_waters.values()),
        "histidines": {str(h): HISTIDINE_STATES[h] for h in histidines},
        "his_answer_sequence": his_answers,
        "termini": TERMINI_ANSWERS,
        "structure_checks": checks,
    }
    (outdir / "protein_preparation.json").write_text(json.dumps(info, indent=2))
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crystal",
                        default=str(TUTORIAL_01 / "data" / "4GIH.pdb"))
    parser.add_argument("--outdir", default=str(TUTORIAL / "topology" / "system"))
    parser.add_argument("--chain", default="A")
    parser.add_argument(
        "--keep-construct", action="store_true",
        help="simulate 4GIH as deposited, with the crystallisation-construct "
             "substitutions, instead of reverting to the wild-type sequence")
    parser.add_argument(
        "--wildtype-reference", default=None,
        help="structure supplying the wild-type side chains "
             "(default: Tutorial 01's prepared reference)")
    args = parser.parse_args()

    crystal = Path(args.crystal)
    if not crystal.exists():
        raise FileNotFoundError(
            f"{crystal} is missing. Run Tutorial 01's scripts/fetch_data.py."
        )

    info = prepare(
        crystal, Path(args.outdir), chain=args.chain,
        revert_mutations=not args.keep_construct,
        wildtype_reference=(Path(args.wildtype_reference)
                            if args.wildtype_reference else None),
    )

    print(f"protein atoms            : {info['n_protein_atoms']}")
    removed = len(info["displaced_waters"])
    print(f"crystallographic waters  : {info['n_waters']} retained"
          + (f", {removed} removed (see below)" if removed else " (all of them)"))
    print(f"residues                 : {info['n_residues']} "
          f"({info['residue_range'][0]}-{info['residue_range'][1]})")
    print(f"internal chain breaks    : "
          f"{info['internal_gaps'] or 'none - the modelled chain is continuous'}")
    print(f"altlocs resolved         : "
          f"{', '.join(info['altloc_resolved']) or 'none'}")
    if info["reverted_substitutions"]:
        print("construct substitutions reverted to wild type (UniProt P29597):")
        for m in info["reverted_substitutions"]:
            print(f"   {m['from']}{m['resseq']}{m['to']:<4} "
                  f"{m['atoms_transplanted']} side-chain atoms transplanted, "
                  f"local backbone fit {m['backbone_fit_rmsd']} A")
        checks = info["structure_checks"]
        print(f"   closest approach of a new atom to anything else: "
              f"{checks['min_distance']} A (no clashes)")
        print(f"   free cysteines now present: {checks['n_cysteines']}")
        if info["displaced_waters"]:
            for w in info["displaced_waters"]:
                print(f"   removed HOH{w['resseq']}: {w['distance']} A from "
                      f"{w['against']} - the two cannot both be there")
        else:
            print("   no crystallographic water had to be removed")
        for d in checks["disulfides"]:
            print(f"   CYS{d['pair'][0]}-CYS{d['pair'][1]} SG-SG "
                  f"{d['sg_sg_distance']} A "
                  f"({'DISULFIDE' if d['is_disulfide'] else 'not bonded'})")
        print()
    else:
        print("substitutions NOT reverted: simulating the construct as deposited\n")

    counts: dict[str, int] = {}
    for state in info["histidines"].values():
        counts[state] = counts.get(state, 0) + 1
    print(f"histidines               : {len(info['histidines'])} "
          f"({', '.join(f'{v} x {k}' for k, v in sorted(counts.items()))})")
    print(f"pdb2gmx -his answers     : {' '.join(info['his_answer_sequence'])}")
    print(f"termini                  : {' / '.join(info['termini'])} (neutral)")
    print(f"\nwrote {info['pdb']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
