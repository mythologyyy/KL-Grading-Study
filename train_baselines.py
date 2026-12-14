from core.config import ENCODER_SEED, BASELINE_SEED, BOOTSTRAP_SEED, RANDOM_SEEDS, GRADE_SEEDS
if __name__ == '__main__':
    'Original four-arm analysis and paired ID bootstrap.'
    import csv
    import io
    import json
    import os
    import random
    import sys
    from pathlib import Path
    from zipfile import ZipFile
    import numpy as np
    from PIL import Image
    import torch
    import timm
    from torchvision import transforms as T
    from sklearn.metrics import confusion_matrix, roc_auc_score
    from core.config import DATA_ROOT as out
    root = out
    import cv2
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(BASELINE_SEED)
    np.random.seed(BASELINE_SEED)
    random.seed(BASELINE_SEED)
    torch.backends.cudnn.deterministic = True
    device = 'cuda'
    assert torch.cuda.is_available()
    from torch import nn
    import hashlib
    HERE = out
    channels = 1024
    net = timm.create_model('gcvit_base', pretrained=False, num_classes=5)
    net.load_state_dict(torch.load(out / 'GCViT_best.pth', map_location='cpu', weights_only=True))
    net = net.to(device).eval()
    with (out / 'GCViT_best.pth').open('rb') as f:
        digest = hashlib.file_digest(f, 'sha256').hexdigest()
    rows = {}
    images = {}
    labels = {}
    clahe = cv2.createCLAHE(2.0, (8, 8))
    kernel = np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]])
    aug = T.Compose([T.RandomHorizontalFlip(), T.RandomRotation(15), T.RandomAffine(0, scale=(0.9, 1.1))])
    with ZipFile(root / 'code2.zip') as z:
        for s in ('train', 'val', 'test'):
            tab = out / 'lists' / (s + '.csv')
            with tab.open(encoding='utf-8-sig') as f:
                rows[s] = list(csv.DictReader(f))
            ims = []
            for row in rows[s]:
                path = row['image_path']
                arr = np.asarray(Image.open(io.BytesIO(z.read('code2/knee-osteoarthritis-dataset-with-severity/' + s + '/' + path))).convert('L'))
                arr = np.clip(arr.astype(float) - 0.5 * cv2.Laplacian(arr, cv2.CV_64F), 0, 255).astype('uint8')
                ims.append(clahe.apply(cv2.GaussianBlur(cv2.filter2D(arr, -1, kernel), (3, 3), 0)))
            images[s] = np.stack(ims)
            labels[s] = np.array([int(r['label']) for r in rows[s]])

    def data(s, ix):
        a = images[s][ix]
        x = torch.from_numpy(a).cuda().float()[:, None] / 255
        return (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
    records = rows
    clinical = {}
    vectors = {}
    columns = 'Age BMI L1.4T FNT ALP Ca P URIC CREA BUN BHS'.split()
    for s in rows:
        labels[s] = torch.tensor(labels[s], device=device)
        parts = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(rows[s]), 4):
                v = net.forward_head(net.forward_features(data(s, slice(i, i + 4))), pre_logits=True)
                parts.append(v.float().cpu())
        vectors[s] = torch.cat(parts)
        print('Encoded', s, flush=True)
    history = {}

    class Fusion(nn.Module):

        def __init__(self):
            super().__init__()
            self.clinical = nn.Sequential(nn.Linear(39, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 128))
            self.gate = nn.Linear(128, channels)
            self.classifier = nn.Sequential(nn.Linear(channels + 128, 512), nn.ReLU(), nn.Linear(512, 5))

        def forward(self, x, c):
            c = self.clinical(c)
            return self.classifier(torch.cat([x * self.gate(c).sigmoid(), c], dim=1))

    def predict(model, inputs, split, encode=False):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for i in range(0, len(records[split]), 64):
                x = inputs[split][i:i + 64].to(device).float()
                v = model.encode(x) if encode else model(x, clinical[split][i:i + 64]).float().softmax(1)
                out.append(v.float().cpu())
        return torch.cat(out)

    def fit(name, model, inputs, parameters, epochs, batch_size):
        target = HERE / (name + '.pth')
        opt = torch.optim.AdamW(parameters, weight_decay=0.01)
        best = -1
        history = []
        for epoch in range(epochs):
            model.train()
            for ix in torch.multinomial(1 / labels['train'].cpu().bincount()[labels['train'].cpu()].float(), len(records['train']), replacement=True).split(batch_size):
                x = inputs['train'][ix].to(device).float()
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    loss = nn.functional.cross_entropy(model(x, clinical['train'][ix]), labels['train'][ix])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            p = predict(model, inputs, 'val').numpy()
            auc = float(roc_auc_score(labels['val'].cpu().numpy(), p, multi_class='ovr'))
            print(name, epoch + 1, 'validation macro AUC', auc, flush=True)
            history.append(auc)
            if auc > best:
                best = auc
                selected = epoch
                torch.save(model.state_dict(), target)
            if epoch - selected >= 5:
                break
        model.load_state_dict(torch.load(target, weights_only=True))
        return dict(selected_epoch=selected + 1, validation_macro_auc=history)
    import pandas as pd
    from sklearn.preprocessing import StandardScaler
    with ZipFile(root / 'code1.zip') as z:
        df = pd.read_csv(z.open('code1/UA.csv'))
    fields = [k for k in df.columns if k != 'OP']
    assert len(fields) == 39
    nine = [k for k in columns if k not in ('BHS', 'ALP')]
    df = df.dropna(subset=nine + ['OP']).reset_index(drop=True)
    raw = df[fields].to_numpy(dtype=float)
    categorical = np.array([k == 'Gender' or i >= 22 for i, k in enumerate(fields)])
    z = StandardScaler().fit_transform(df[nine])
    order = np.argsort(z[:, 0] + z[:, 1] - z[:, 2] - z[:, 3])

    def simulate(randomized):
        values = {}
        for s, seed in zip(('train', 'val', 'test'), RANDOM_SEEDS[0] if randomized else GRADE_SEEDS[0]):
            rng = np.random.default_rng(seed)
            n = len(rows[s])
            w = rng.uniform(0.25, 0.75, (n, 1))

            def draw():
                if randomized:
                    return rng.integers(len(raw), size=n)
                centers = (labels[s].cpu().numpy() + 0.5) / 5
                return order[np.rint(np.clip(centers + rng.normal(0, 0.15, n), 0, 1) * (len(raw) - 1)).astype(int)]
            i, j = (draw(), draw())
            v = w * raw[i] + (1 - w) * raw[j]
            v[:, categorical] = np.where(w >= 0.5, raw[i][:, categorical], raw[j][:, categorical])
            values[s] = v
        fill = np.nanmedian(values['train'], axis=0)
        for i in np.where(categorical)[0]:
            fill[i] = pd.Series(values['train'][:, i]).mode().iloc[0]
        v = {s: np.where(np.isnan(a), fill, a) for s, a in values.items()}
        sc = StandardScaler().fit(v['train'])
        return {s: torch.tensor(sc.transform(a), dtype=torch.float32, device=device) for s, a in v.items()}
    cond = simulate(False)
    random_input = simulate(True)
    (out / 'fields.json').write_text(json.dumps(fields, indent=2), encoding='utf8')
    state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state()

    class Concat(Fusion):

        def forward(self, x, c):
            return self.classifier(torch.cat([x, self.clinical(c)], 1))

    @torch.no_grad()
    def infer_head(head):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return head(vectors['test'].cuda(), clinical['test']).float().softmax(1).cpu().numpy()
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        probs = {'A': net.head.fc(vectors['test'].cuda()).float().softmax(1).cpu().numpy()}
    for name in ['B', 'C', 'D']:
        torch.set_rng_state(state)
        torch.cuda.set_rng_state(cuda_state)
        clinical = random_input if name == 'C' else cond
        model = (Concat() if name == 'D' else Fusion()).cuda()
        history[name] = fit(name, model, vectors, [{'params': model.parameters(), 'lr': 0.0003}], 40, 64)
        model.eval()
        probs[name] = infer_head(model)
    y = labels['test'].cpu().numpy()
    result = {'history': history, 'donors': len(raw), 'comparisons': {}}
    with (out / 'predictions.csv').open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.writer(f)
        names = {'A': 'image', 'B': 'fusion'}
        writer.writerow(['image', 'reference'] + [f'{names.get(k, k)}_p{i}' for k in probs for i in range(5)])
        for j, r in enumerate(rows['test']):
            writer.writerow([r['image_path'], r['label'], *[v for p in probs.values() for v in p[j]]])
    for k, p in probs.items():
        cm = confusion_matrix(y, p.argmax(1))
        auc = [roc_auc_score(y == i, p[:, i]) for i in range(5)]
        result[k] = dict(confusion=cm.tolist(), recall=(cm.diagonal() / cm.sum(1)).tolist(), auc=auc, macro_auc=np.mean(auc), accuracy=cm.trace() / cm.sum())
    _, inv = np.unique([Path(r['image_path']).stem[:-1] for r in rows['test']], return_inverse=True)
    assert np.all(np.bincount(inv) == 2)
    pairs = np.argsort(inv).reshape(-1, 2)
    for u, v in [('B', 'A'), ('B', 'C'), ('B', 'D'), ('C', 'A')]:
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        delta = (probs[u].argmax(1) == y).astype(int) - (probs[v].argmax(1) == y).astype(int)
        boot = []
        for _ in range(2000):
            ix = pairs[rng.integers(len(pairs), size=len(pairs))].ravel()
            boot.append([delta[ix].mean()] + [delta[ix][y[ix] == k].mean() for k in range(5)])
        result['comparisons'][u + v] = {'ci': np.percentile(boot, [2.5, 97.5], axis=0).T.tolist(), 'diff': [delta.mean()] + [delta[y == k].mean() for k in range(5)], 'loss_gain': [[int(np.sum((delta == -1) & g)), int(np.sum((delta == 1) & g))] for g in [np.ones(len(y), bool)] + [y == k for k in range(5)]]}
    result.update(image=result['A'], fusion=result['B'], **result['comparisons']['BA'])
    (out / 'results.json').write_text(json.dumps(result, indent=2), encoding='utf8')
