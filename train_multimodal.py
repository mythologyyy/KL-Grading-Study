from core.config import TRAIN_SEEDS
import sys
import pandas as pd
import torch
from core.config import DATA_ROOT as out, DEVICE as device
from core.dataset import get_paired_features, get_shared_features
if __name__ == '__main__':
    if 'audit' in sys.argv:
        get_paired_features('0.15', 0)
        get_paired_features('rand', 0)
        sys.exit()
    from core.engine import train_model
    file = out / 'sensitivity.csv'
    results = pd.read_csv(file, dtype={'setting': str}).to_dict('records') if file.exists() else []
    for rep in range(5):
        for setting in ['0.15', 'rand', 'pair_rand', 'pair_mean', '0.20', '0.30', '0.50']:
            a = {s: torch.tensor(v, device=device, dtype=torch.float32) for s, v in get_paired_features(setting, rep).items()}
            modes = ['gate', 'numeric'] + (['concat', 'image'] if setting == '0.15' else [])
            for mode in modes:
                if any(((r['setting'], r['mode'], r['seed']) == (setting, mode, TRAIN_SEEDS[rep]) for r in results)):
                    continue
                r = train_model(mode, setting, rep, a)
                results.append(r)
                pd.DataFrame(results).to_csv(file, index=False)
                print(len(results), setting, mode, rep, r['epoch'], r['acc'], r['r1'], r['r2'], flush=True)
    r = []
    for rep in range(5):
        a = get_shared_features(rep)
        for mode in ['gate', 'numeric']:
            r.append(train_model(mode, 'intact', rep, a))
            pd.DataFrame(r).to_csv(out / 'intact.csv', index=False)
            print(r[-1], flush=True)
