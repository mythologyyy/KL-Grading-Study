from core.config import ENCODER_SEED, BASELINE_SEED, BOOTSTRAP_SEED, RANDOM_SEEDS, GRADE_SEEDS
if __name__ == '__main__':
    'Cache frozen features for the revision.'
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
    torch.save(vectors, out / 'features.pt')
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        p = net.head.fc(vectors['test'].cuda()).float().softmax(1).cpu().numpy()
    print(digest)
