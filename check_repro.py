"""Run beside pipeline.py: python check_repro.py --run PATH_TO_EXISTING_OUTPUT"""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pipeline import NeighborScores
from transformer import encode, load_encoder, train_encoder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--retrain', action='store_true')
    args = parser.parse_args()
    run = args.run
    c = json.loads((run / 'prepared_config.json').read_text())
    c['compute_device'] = 'cpu'
    torch.set_num_threads(c['threads'])
    with np.load(run / 'prepared.npz', allow_pickle=False) as archive:
        data = dict(archive)
    y = data['y']
    def score(folder):
        model, device = load_encoder(c, folder)
        ref = encode(model, data['train'][data['reference_indices']], device)
        nn = NeighborScores(ref, c['k'])
        def lid(key):
            return nn.score(encode(model, data[key], device))[1]
        threshold = np.quantile(lid('calibration'), 1-c['target_fpr'], method='higher')
        values = lid('test')
        return values, values > threshold, threshold

    def compare(title, first, second):
        a, z, t = first
        b, w, u = second
        print(f'{title}: max score change={np.max(np.abs(a-b)):.9g}; '
              f'changed alerts={np.sum(z != w)}; thresholds={t:.9g}, {u:.9g}; '
              f'attacks detected={np.sum(z & (y==1))}, {np.sum(w & (y==1))}; '
              f'false alarms={np.sum(z & (y==0))}, {np.sum(w & (y==0))}')

    first = score(run)
    compare('Same checkpoint, two independent CPU loads', first, score(run))
    saved = pd.read_csv(run / 'TransformLID_predictions.csv', float_precision='round_trip')
    meta = pd.read_csv(run / 'test_metadata.csv')
    if not saved[meta.columns].equals(meta) or not np.array_equal(saved.label, y):
        raise ValueError('Saved predictions and prepared test rows do not match')
    metrics = pd.read_csv(run / 'metrics.csv').set_index('model')
    compare('Original saved run vs CPU replay',
            (saved.score.to_numpy(), saved.prediction.to_numpy(dtype=bool),
             metrics.loc['TransformLID','threshold']), first)
    if args.retrain:
        scores = []
        for i in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                train_encoder(data['train'], data['tune'], c, folder)
                history = pd.read_csv(folder / 'transformer_history.csv')
                print('Repeat', i+1, 'best epoch', history.loc[history.tuning_loss.idxmin(),'epoch'])
                scores.append(score(folder))
        compare('Two fresh same-seed CPU fits', *scores)
        compare('Original checkpoint CPU replay vs fresh CPU fit', first, scores[0])


if __name__ == '__main__':
    main()
