import copy
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score, confusion_matrix
from core.config import DATA_ROOT as out, DEVICE as device, TRAIN_SEEDS, MAX_EPOCHS, PATIENCE, BATCH_SIZE
from core.models import MultiModalFusionModel
from core.dataset import y
image_features = torch.load(out / 'features.pt', map_location=device, weights_only=True)
train_labels = torch.tensor(y['train'], device=device)
weights = torch.tensor(1 / np.bincount(y['train'])[y['train']], dtype=torch.float32)

def train_model(mode, setting, rep, features):
    torch.manual_seed(TRAIN_SEEDS[rep])
    model = MultiModalFusionModel(mode).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0003, weight_decay=0.01, fused=True)
    best = -1.0

    def predict(s):
        model.eval()
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
            return torch.cat([model(x, c) for x, c in zip(image_features[s].split(BATCH_SIZE), features[s].split(BATCH_SIZE))]).float().softmax(1).cpu().numpy()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for ix in torch.multinomial(weights, len(train_labels), replacement=True).to(device).split(BATCH_SIZE):
            with torch.autocast(device, dtype=torch.bfloat16):
                loss = nn.functional.cross_entropy(model(image_features['train'][ix], features['train'][ix]), train_labels[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        val = roc_auc_score(y['val'], predict('val'), multi_class='ovr')
        if val > best:
            best = val
            selected = epoch
            state = copy.deepcopy(model.state_dict())
        if epoch - selected >= PATIENCE:
            break
    model.load_state_dict(state)
    p = predict('test')
    cm = confusion_matrix(y['test'], p.argmax(1))
    return dict(mode=mode, setting=setting, seed=TRAIN_SEEDS[rep], epoch=selected, acc=100 * cm.trace() / cm.sum(), auc=roc_auc_score(y['test'], p, multi_class='ovr'), **{'r' + str(i): 100 * cm[i, i] / cm[i].sum() for i in range(5)})
