"""Verify the completed training inventory and archive the frozen results."""
from argparse import ArgumentParser
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify(base, audit):
    with (base / "tables/coverage.csv").open() as f:
        coverage = list(csv.DictReader(f))
    arms = {"gpt","full","weight-005","weight-010","weight-025","half-weight",
            "double-weight","smooth-l1","kl","mtp"}
    ids = {(r["condition"],int(r["seed"])) for r in coverage}
    assert ids == {(a,s) for a in arms for s in (1234,1235,1236)}
    hashes = set()
    for row in coverage:
        seed, arm = int(row["seed"]),row["condition"]
        assert row["objective"] == "True" and row["cpu_native_rollout"] == "True"
        assert row["checkpoint_stages_cpu"] == "564 2822 5645"
        obj = base / "raw/objective-study" / f"seed-{seed}" / f"{arm}.json"
        case = json.loads(obj.read_text())
        assert (case["seed"],case["condition"],case["steps"])==(seed,arm,5645)
        hashes.add((case["matched_inputs_sha256"],case["ordinary_inputs_sha256"]))
    assert len(hashes)==1
    for kind,key in (("rank","rank_input_sha256"),("geometry","pairs_sha256")):
        docs=list((audit/"raw").glob(f"{kind}-*.json"))
        assert len(docs)==6
        values=[json.loads(d.read_text()) for d in docs]
        assert {(r["seed"],r["arm"]) for r in values}=={(s,a) for s in (1234,1235,1236) for a in ("gpt","nextlat")}
        assert all(r["steps"]==5645 for r in values)
        assert len({r[key] for r in values})==1
    assert (audit/"Manhattan_Final_Report.pdf").is_file()
    return coverage


def bundle(base,audit,output):
    rows=verify(base,audit)
    include=[]
    for root, prefix in ((base,"manhattan-final"),(audit,"final-diagnostics")):
        for file in sorted(root.rglob("*")):
            rel=file.relative_to(root)
            if file.is_file() and "__pycache__" not in rel.parts and not file.name.startswith("."):
                include.append((file, str(Path(prefix)/rel)))
    manifest="\n".join(f"{sha(path)}  {archive}" for path,archive in include)+"\n"
    (audit/"FREEZE_MANIFEST_SHA256.txt").write_text(manifest)
    tmp=output.with_suffix(".tmp.zip")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for path, archive in include:
            z.write(path,archive)
        z.write(audit/"FREEZE_MANIFEST_SHA256.txt","FREEZE_MANIFEST_SHA256.txt")
    with ZipFile(tmp) as z:
        assert z.testzip() is None
        assert "final-diagnostics/Manhattan_Final_Report.pdf" in z.namelist()
        assert "manhattan-final/coverage.json" in z.namelist()
        print(len(z.namelist()), "validated archive entries")
    tmp.replace(output)
    print("FROZEN", len(rows), "training runs;", len(rows)*3,"CPU milestone evaluations;",round(output.stat().st_size/2**20,1),"MiB")


if __name__=="__main__":
    p=ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--audit",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    bundle(a.base,a.audit,a.out)
