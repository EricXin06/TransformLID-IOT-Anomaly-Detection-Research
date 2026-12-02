"""Synthetic integration check only; NEVER report these metrics as N-BaIoT results."""
import tempfile, json, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd
root=Path(tempfile.mkdtemp(prefix='transformlid_smoke_'));device=root/'device';device.mkdir();(device/'mirai_attacks').mkdir()
rng=np.random.default_rng(760);columns=[f'f{i}' for i in range(12)]
pd.DataFrame(rng.normal(size=(2000,12)),columns=columns).to_csv(device/'benign_traffic.csv',index=False)
pd.DataFrame(rng.normal(2,2,size=(100,12)),columns=columns).to_csv(device/'mirai_attacks'/'udp.csv',index=False)
c=json.loads(Path('config.json').read_text());c.update(device_dir=str(device),output_dir=str(root/'results'),gap_rows=5,max_train=100,max_tune=30,max_calibration=30,max_test_benign=30,max_test_per_attack=30,reference_size=80,k=10,epochs=2,explain_records=2,explain_candidates=3)
p=root/'config.json';p.write_text(json.dumps(c))
for stage in ['prepare','phase1','phase2','explain']:
 subprocess.run([sys.executable,'pipeline.py','--config',str(p),'--stage',stage],check=True)
assert len(pd.read_csv(root/'results'/'metrics.csv'))==4
print('PASS: four models and explanation outputs; synthetic data only.')
