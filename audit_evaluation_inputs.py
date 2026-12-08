"""Run beside pipeline.py. Audits existing files without training or scoring."""
from pathlib import Path
import hashlib
import json
import pandas as pd

root = Path(__file__).resolve().parent / "runs"
out = root / "Evaluation_reservation_audit"
out.mkdir(exist_ok=True)
inventory, used, configs = [], [], []
for device in ("Danmini", "Ecobee"):
    original = root / f"Output_{device}"
    config_path = original / "prepared_config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))
    source_root = Path(cfg["device_dir"])
    if not source_root.is_dir():
        raise FileNotFoundError(f"Dataset folder missing: {source_root}")
    for seed in (760,761,762):
        folder = original if seed==760 else root / f"Output_{device}_trainseed{seed}"
        c = json.loads((folder/"prepared_config.json").read_text(encoding="utf-8-sig"))
        configs.append(dict(device=device,seed=seed,folder=str(folder),
            checkpoint_exists=(folder/"transformer.pt").exists(),
            prepared_exists=(folder/"prepared.npz").exists(),
            preprocessor_exists=(original/"preprocessor.joblib").exists(),
            target_fpr=c["target_fpr"],k=c["k"]))

    manifest = pd.read_csv(original/"split_manifest.csv")
    manifest["file"] = manifest["file"].str.replace("\\","/",regex=False)
    manifest["device"] = device
    used.append(manifest)
    known = manifest.groupby("file").source_row_zero_based.nunique()
    prior = pd.read_csv(original/"inventory.csv")
    prior["file"] = prior["file"].str.replace("\\","/",regex=False)
    for r in prior.itertuples():
        path=source_root/r.file
        digest=hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda:stream.read(1024*1024),b""):
                digest.update(chunk)
        match=digest.hexdigest()==r.sha256
        if not match:
            raise ValueError(f"Source hash changed: {path}. Stop before reservation.")
        count=int(known.get(r.file,0))
        inventory.append(dict(device=device,file=r.file,source_rows=r.rows,
            known_used_rows=count,rows_outside_initial_manifest=int(r.rows)-count,
            hash_matches=True))
pd.DataFrame(configs).to_csv(out/"run_inventory.csv",index=False)
pd.DataFrame(inventory).to_csv(out/"source_availability.csv",index=False)
pd.concat(used,ignore_index=True).to_csv(out/"known_used_rows.csv",index=False)

# Locate potential provenance for later binned-LID experiments.
candidates=[]
for path in root.rglob("*.csv"):
    if out in path.parents or any(x in path.parts for x in (".venv","venv",".git")):
        continue
    if not any(x in path.name.lower() for x in ("manifest","metadata","prediction")):
        continue
    try:
        columns=list(pd.read_csv(path,nrows=0).columns)
        candidates.append(dict(path=str(path),
            has_source_rows="source_row_zero_based" in columns,
            has_file="file" in columns,columns=";".join(columns)))
    except Exception as exc:
        candidates.append(dict(path=str(path),has_source_rows=False,has_file=False,
                               columns=f"Unreadable: {exc}"))
pd.DataFrame(candidates).to_csv(out/"possible_additional_manifests.csv",index=False)
print(pd.DataFrame(inventory).to_string(index=False))
print("\nSaved audit to",out)
print("IMPORTANT: Rows outside the initial manifest are NOT certified unused.")
print("Later experiments and exact/near duplicate records still require review.")
print("No new evaluation records have been selected or scored.")
