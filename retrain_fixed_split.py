"""Train a new transformer on a copied, unchanged prepared split (no resampling)."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['Danmini', 'Ecobee'], required=True)
    p.add_argument('--seed', type=int, choices=[761, 762], required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parent
    original = root / 'runs' / f'Output_{args.device}'
    destination = root / 'runs' / f'Output_{args.device}_trainseed{args.seed}'
    config = json.loads((original/'prepared_config.json').read_text(encoding='utf-8-sig'))
    if config['seed'] != 760:
        raise ValueError('Expected initial data seed 760.')
    files = ['prepared.npz', 'split_manifest.csv', 'test_metadata.csv', 'features.json', 'preprocessor.joblib']
    for name in files:
        if not (original/name).is_file():
            raise FileNotFoundError(original/name)
    destination.mkdir(parents=True, exist_ok=False)
    for name in files:
        shutil.copy2(original/name, destination/name)
    config.update(seed=args.seed, compute_device='cpu', output_dir=str(destination))
    cfg = destination/'prepared_config.json'
    cfg.write_text(json.dumps(config, indent=2)+'\n', encoding='utf-8')
    subprocess.run([sys.executable, 'pipeline.py', '--config', str(cfg), '--stage', 'phase2'], cwd=root, check=True)


if __name__ == '__main__':
    main()
