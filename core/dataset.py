from core.config import GRADE_SEEDS, RANDOM_SEEDS, SHARED_SEEDS
from pathlib import Path
from zipfile import ZipFile
import numpy as np, pandas as pd, torch, json, copy, re, sys
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, confusion_matrix
from torch import nn
from core.config import DATA_ROOT as out
torch.set_num_threads(3)
torch.backends.cudnn.deterministic = True
split = ('train', 'val', 'test')
with ZipFile(out / 'code1.zip') as z:
    data = pd.read_csv(z.open('code1/UA.csv'))
fields = [k for k in data if k != 'OP']
nine = 'Age BMI L1.4T FNT Ca P URIC CREA BUN'.split()
df = data.dropna(subset=nine + ['OP']).reset_index(drop=True)
assert len(df) == 1492 and len(fields) == 39
raw = df[fields].to_numpy(float)
cat = np.array([k == 'Gender' or i >= 22 for i, k in enumerate(fields)])
z = StandardScaler().fit_transform(df[nine])
score = z[:, 0] + z[:, 1] - z[:, 2] - z[:, 3]
order = np.argsort(score)
print('Donors', df.Age.min(), df.Age.max(), (~df.Age.between(45, 79)).sum(), 'ties', len(df) - len(set(score)), df.Gender.value_counts().to_dict())
rows = {s: pd.read_csv(out / 'lists' / (s + '.csv')) for s in split}
y = {s: r.label.to_numpy(int) for s, r in rows.items()}
ids = {}
inv = {}
nk = {}
for s, r in rows.items():
    a = [Path(v).stem for v in r.image_path]
    assert all((re.fullmatch('[0-9]+[LR]', v) for v in a))
    ids[s], inv[s], nk[s] = np.unique([v[:-1] for v in a], return_inverse=True, return_counts=True)
    assert np.all(nk[s] == 2) and len(set(a)) == len(a)
    print(s, len(ids[s]), np.bincount(y[s]))
assert len(set(np.concatenate(list(ids.values())))) == 4130

def get_paired_features(setting, rep):
    shared = 'pair' in setting
    grade = 'rand' not in setting
    arrays = {}
    for s, seed in zip(split, (GRADE_SEEDS if grade else RANDOM_SEEDS)[rep]):
        rng = np.random.default_rng(seed)
        n = len(ids[s]) if shared else len(y[s])
        w = rng.uniform(0.25, 0.75, (n, 1))

        def draw():
            if not grade:
                return rng.integers(len(df), size=n)
            k = np.bincount(inv[s], weights=y[s]) / 2 if shared else y[s]
            q = np.clip((k + 0.5) / 5 + rng.normal(0, 0.15 if shared else float(setting), n), 0, 1)
            return order[np.rint(q * (len(df) - 1)).astype(int)]
        i, j = (draw(), draw())
        v = w * raw[i] + (1 - w) * raw[j]
        v[:, cat] = np.where(w >= 0.5, raw[i][:, cat], raw[j][:, cat])
        arrays[s] = v[inv[s]] if shared else v
    if rep == 0 and setting in ('0.15', 'rand'):
        sim = pd.DataFrame(arrays['test'], columns=fields)
        idx = np.triu_indices(21, 1)
        cols = np.array(fields)[~cat]
        dr = (sim[cols].corr() - df[cols].corr()).to_numpy()[idx]
        print(setting, 'correlation mean absolute difference', np.mean(abs(dr)), 'max', np.max(abs(dr)), 'sd', sim[nine].std().round(4).to_list())
        print('within ID age discrepancy', sim.Age.groupby(inv['test']).agg(lambda a: a.max() - a.min()).median())
        if setting == '0.15':
            print(sim.groupby(y['test'])[['Age', 'BMI', 'FNT']].median())
    fill = np.nanmedian(arrays['train'], axis=0)
    for k in np.where(cat)[0]:
        fill[k] = pd.Series(arrays['train'][:, k]).mode().iloc[0]
    arrays = {s: np.where(np.isnan(v), fill, v) for s, v in arrays.items()}
    sc = StandardScaler().fit(arrays['train'])
    return {s: sc.transform(v) for s, v in arrays.items()}

def get_shared_features(rep):
    arrays = {}
    valid = np.flatnonzero(df.Age.between(45, 79).to_numpy())
    assert len(valid) == 1196
    for s, seed in zip(split, SHARED_SEEDS[rep]):
        idx = np.random.default_rng(seed).choice(valid, len(ids[s]), replace=True)
        arrays[s] = raw[idx][inv[s]]
    fill = np.nanmedian(arrays['train'], axis=0)
    for k in np.where(cat)[0]:
        fill[k] = pd.Series(arrays['train'][:, k]).mode().iloc[0]
    arrays = {s: np.where(np.isnan(v), fill, v) for s, v in arrays.items()}
    sc = StandardScaler().fit(arrays['train'])
    return {s: torch.tensor(sc.transform(v), device='cuda', dtype=torch.float32) for s, v in arrays.items()}
