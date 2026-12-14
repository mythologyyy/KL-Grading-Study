from core.config import ENCODER_SEED, BASELINE_SEED, BOOTSTRAP_SEED, RANDOM_SEEDS, GRADE_SEEDS
if __name__ == '__main__':
    'Retrain the code2 GCViT baseline with unique knees and an effective batch of 16.'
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
    torch.manual_seed(ENCODER_SEED)
    np.random.seed(ENCODER_SEED)
    random.seed(ENCODER_SEED)
    torch.backends.cudnn.deterministic = True
    device = 'cuda'
    assert torch.cuda.is_available()
    checkpoint = Path(sys.argv[1])
    model = timm.create_model('gcvit_base', pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    model.reset_classifier(5)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01, foreach=False)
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
        if s == 'train':
            a = np.stack([np.asarray(aug(Image.fromarray(v))) for v in a])
        x = torch.from_numpy(a).cuda().float()[:, None] / 255
        return (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]

    @torch.no_grad()
    def infer(s):
        model.eval()
        with torch.autocast(device, dtype=torch.bfloat16):
            return np.concatenate([model(data(s, slice(i, i + 8))).float().cpu().numpy() for i in range(0, len(rows[s]), 8)])

    def stats(y, pred):
        cm = confusion_matrix(y, pred, labels=range(5))
        return {'accuracy': float(cm.trace() / cm.sum()), 'recall': (cm.diagonal() / cm.sum(1)).tolist(), 'counts': cm.tolist()}
    w = torch.tensor(1 / np.bincount(labels['train'])[labels['train']])
    best = -1
    stop_score = -1
    history = []
    start_epoch = 1
    if '--resume' in sys.argv:
        history = json.loads((out / 'history.json').read_text())
        best_epoch = 1 + int(np.argmax([r['accuracy'] for r in history]))
        history = history[:best_epoch]
        model.load_state_dict(torch.load(out / 'GCViT_best.pth', map_location='cpu', weights_only=True))
        best = stop_score = history[-1]['accuracy']
        improved = best_epoch
        start_epoch = best_epoch + 1
        torch.manual_seed(ENCODER_SEED + start_epoch)
        print('resuming best weights, fresh AdamW', best_epoch, flush=True)
    for epoch in range(start_epoch, 31):
        model.train()
        batches = torch.multinomial(w, len(w), replacement=True).numpy()
        for start in range(0, len(w), 16):
            batch = batches[start:start + 16]
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(batch), 4):
                ix = batch[j:j + 4]
                with torch.autocast(device, dtype=torch.bfloat16):
                    logits = model(data('train', ix))
                    loss = torch.nn.functional.cross_entropy(logits, torch.as_tensor(labels['train'][ix], device=device), reduction='sum') / len(batch)
                loss.backward()
            opt.step()
            if start % 1600 == 0:
                print('epoch', epoch, 'knees', start, flush=True)
        logits = infer('val')
        score = stats(labels['val'], logits.argmax(1))
        history.append(score)
        (out / 'history.json').write_text(json.dumps(history), encoding='utf-8')
        print('validation', epoch, score, flush=True)
        if score['accuracy'] > best:
            best = score['accuracy']
            best_epoch = epoch
            torch.save(model.state_dict(), out / 'best.tmp')
            os.replace(out / 'best.tmp', out / 'GCViT_best.pth')
            np.save(out / 'validation_logits.npy', logits)
        if score['accuracy'] > stop_score + 0.001:
            stop_score = score['accuracy']
            improved = epoch
        if epoch - improved >= 7:
            break
    model.load_state_dict(torch.load(out / 'GCViT_best.pth', map_location='cpu', weights_only=True))
    val = np.load(out / 'validation_logits.npy')
    print(best_epoch)
