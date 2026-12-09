"""
Convert MATLAB creep files (.mat) to the CSV format used by this repository
and update the test catalog data/catalog.csv.

Each .mat file must contain:
    t      time since loading            [days]
    y      creep strain                  [%]
    carga  applied stress (constant)     [MPa]

Usage (from the repository root):
    python tools/convert_mat_to_csv.py  path/to/folder_with_mat_files

The material is taken from the letters at the start of the file name and
the test number from the digits that follow, e.g.
    PP07_Creep.mat  -> material "PP",     id "PP07"
    Acetal3.mat     -> material "Acetal", id "Acetal03"

Output:
    data/<material>/<id>.csv   columns: time_d, strain_pct
    data/catalog.csv           one row per test (manually edited columns
                               such as temperature_C and notes are kept)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CATALOG = DATA_DIR / "catalog.csv"
CATALOG_COLUMNS = ["id", "material", "file", "stress_MPa", "n_points",
                   "t_start_d", "t_end_d", "temperature_C", "notes"]
MANUAL_COLUMNS = ["temperature_C", "notes"]


def test_id(mat_path):
    match = re.match(r"([A-Za-z]+)(\d+)", mat_path.stem)
    if match is None:
        raise ValueError(f"Cannot read material/number from file name '{mat_path.name}'")
    material, number = match.group(1), int(match.group(2))
    return material, f"{material}{number:02d}"


def convert_file(mat_path):
    content = loadmat(mat_path)
    t = np.asarray(content["t"], dtype=float).ravel()
    y = np.asarray(content["y"], dtype=float).ravel()
    stress = float(np.asarray(content["carga"]).ravel()[0])
    if len(t) != len(y):
        raise ValueError(f"{mat_path.name}: t and y have different lengths")

    material, tid = test_id(mat_path)
    relative = Path(material) / f"{tid}.csv"
    (DATA_DIR / material).mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time_d": t, "strain_pct": y}).to_csv(
        DATA_DIR / relative, index=False, float_format="%.10g")

    return {"id": tid, "material": material, "file": relative.as_posix(),
            "stress_MPa": stress, "n_points": len(t),
            "t_start_d": t[0], "t_end_d": t[-1], "source": mat_path.name}


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    mat_files = sorted(Path(sys.argv[1]).rglob("*.mat"))
    if not mat_files:
        sys.exit(f"No .mat files found in {sys.argv[1]}")

    new = pd.DataFrame([convert_file(f) for f in mat_files])
    duplicated = new[new["id"].duplicated(keep=False)]
    if not duplicated.empty:
        sys.exit("Two files map to the same test id; keep only one of them:\n"
                 + duplicated[["id", "source"]].to_string(index=False))

    if CATALOG.exists():
        old = pd.read_csv(CATALOG, dtype=str, keep_default_na=False)
        new = new.merge(old[["id"] + MANUAL_COLUMNS], on="id", how="left")
        new = pd.concat([new, old[~old["id"].isin(new["id"])]], ignore_index=True)
    for column in MANUAL_COLUMNS:
        if column not in new:
            new[column] = ""

    catalog = new[CATALOG_COLUMNS].sort_values(["material", "id"])
    catalog.to_csv(CATALOG, index=False, float_format="%.10g")
    print(f"{len(mat_files)} files converted; catalog has {len(catalog)} tests -> {CATALOG}")


if __name__ == "__main__":
    main()
