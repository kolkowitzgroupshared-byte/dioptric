# -*- coding: utf-8 -*-
"""
Here are functions for our search index, which allows us to quickly look up
data files without specifying the file path. All you need is the file name!
You probably just need one of the end-user facing functions in data_manager.
If you're here to call a function, check out the public functions at the bottom

Created September 10th, 2021

@author: mccambria
"""

# region Imports and constants

import os
import sqlite3
import sys
import time
from pathlib import Path, PurePath, PurePosixPath

import utils.common as common

search_index_file_name = "search_index.db"
nvdata_dir = common.get_nvdata_dir()
nvdata_dir_str = str(nvdata_dir)
date_glob = "[0-9][0-9][0-9][0-9]_[0-9][0-9]"
search_index_glob = f"{nvdata_dir_str}/pc_*/branch_*/*/{date_glob}/*.txt"

# endregion
# region Private functions


def process_file_path(file_path):
    """Extract the information we want to index from the file path for quick
    lookup later

    Parameters
    ----------
    file_path : Path
        Complete path to the file

    Returns
    -------
    tuple(str, str)
        File stem and file parent relative to nvdata as a string
    """
    file_stem = file_path.stem
    relative_parent = file_path.parent.relative_to(nvdata_dir).as_posix()
    return (file_stem, str(relative_parent))


def add_to_search_index(file_path):
    db_vals = process_file_path(file_path)
    search_index = sqlite3.connect(nvdata_dir / search_index_file_name)
    cursor = search_index.cursor()
    cursor.execute("INSERT INTO search_index VALUES (?, ?)", db_vals)
    search_index.commit()
    search_index.close()
    # Sleep for 1 second so that every file name from the same PC should be unique
    time.sleep(1)
    return db_vals[1]


def _is_indexable_folder(root):
    p=Path(root)
    try: rel=p.relative_to(nvdata_dir)
    except ValueError:return False
    parts=rel.parts
    if len(parts)<4 or not parts[0].lower().startswith("pc_"):return False
    if parts[1].lower()=="branch_sc_analysis":
        return parts[2]!="_migration"
    return (p/"test.txt").match(search_index_glob)

def index_on_the_fly(file_stem):
    """Find a missing stem, including the nested analysis branch."""
    file_name=f"{file_stem}.txt"
    matches=[]
    for root,dirs,files in os.walk(nvdata_dir):
        dirs[:]=[d for d in dirs if d!="_migration"]
        if file_name in files and _is_indexable_folder(root):
            matches.append(Path(root)/file_name)
    if len(matches)!=1:
        print(f"On-the-fly lookup found {len(matches)} matches for {file_stem}.")
        return None
    return add_to_search_index(matches[0])

def get_file_parent(file_stem):
    """Resolve a stem, checking that indexed paths still exist."""
    with sqlite3.connect(nvdata_dir/search_index_file_name,timeout=30) as db:
        rows=db.execute("SELECT path_from_nvdata FROM search_index WHERE file_name = ?",(file_stem,)).fetchall()
    parents=[nvdata_dir/r[0] for r in rows if (nvdata_dir/r[0]/f"{file_stem}.txt").is_file()]
    unique=list(dict.fromkeys(parents))
    if len(unique)==1:return unique[0]
    if len(unique)>1:return unique[0]  # preserve legacy indexed lookup order
    path=index_on_the_fly(file_stem)
    if path is None:raise RuntimeError(f"File {file_stem} not uniquely found.")
    return nvdata_dir/path


# endregion
# region Public functions


def gen_search_index():
    """Create the search index from scratch. This will take several minutes.
    Once complete, delete the old index file and remove the "new_" prefix
    from the fresh index.
    """

    # Create the table
    temp_name = "new_" + search_index_file_name
    search_index = sqlite3.connect(nvdata_dir / temp_name)
    cursor = search_index.cursor()
    cursor.execute(
        """CREATE TABLE search_index (file_name text, path_from_nvdata text)"""
    )

    for root, _, files in os.walk(nvdata_dir):
        path_root = PurePath(root)
        # Before looping through all the files make sure the folder fits the glob
        test_path_root = path_root / "test.txt"
        if not _is_indexable_folder(root):
            continue
        for f in files:
            if f.endswith(".txt") and ( "branch_sc_analysis" not in path_root.parts or len(f)>19 and f[:4].isdigit() ):
                db_vals = process_file_path(path_root / f)
                cursor.execute("INSERT INTO search_index VALUES (?, ?)", db_vals)

    search_index.commit()
    search_index.close()


# endregion


if __name__ == "__main__":
    gen_search_index()
    sys.exit()
    # index_on_the_fly("2022_07_06-16_38_20-hopper-search")

    root = nvdata_dir / "pc_hahn/branch_master/pulsed_resonance/2023_02"
    file_list = [
        "2023_02_24-10_33_55-15micro-nv7_zfs_vs_t.txt",
    ]
    paths = [root / el for el in file_list]
    for el in paths:
        add_to_search_index(el)
