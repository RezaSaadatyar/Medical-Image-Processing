"""Small, deterministic CT representation-learning experiments for Colab."""
from pathlib import Path
import json
import random
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path('/content/medical_vision_09')
ROOT.mkdir(exist_ok=True, parents=True)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
MODELS = {'dino': 'facebook/dinov2-small', 'mae': 'facebook/vit-mae-base'}
SEED = 42

def seed(value=SEED):
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)

def subset(labels, shots, seed_value):
    rng = np.random.default_rng(seed_value)
    return np.concatenate([rng.choice(np.flatnonzero(labels == c),
                           min(shots, np.sum(labels == c)), replace=False)
                           for c in np.unique(labels)])

def data(view, split):
    from medmnist import OrganAMNIST, OrganCMNIST, INFO
    if INFO['organamnist']['label'] != INFO['organcmnist']['label']:
        raise ValueError('The two releases use different class mappings.')
    dataset = {'axial': OrganAMNIST, 'coronal': OrganCMNIST}[view](
        split=split, size=28, download=True, root=str(ROOT))
    labels = dataset.labels.ravel()
    ids = subset(labels, 64 if split == 'train' else 24, SEED)
    return dataset.imgs[ids], labels[ids], ids

def backbone(kind):
    from transformers import AutoImageProcessor, AutoModel, ViTMAEModel
    name = MODELS[kind]
    processor = AutoImageProcessor.from_pretrained(name)
    model = (ViTMAEModel if kind == 'mae' else AutoModel).from_pretrained(name)
    if kind == 'mae':
        model.config.mask_ratio = 0.
    return model.to(DEVICE), processor

def pixels(processor, images):
    return processor(images=[Image.fromarray(a).convert('RGB') for a in images],
                     return_tensors='pt').pixel_values.to(DEVICE)

def encode(model, processor, images, kind):
    x = pixels(processor, images)
    kwargs = {}
    if kind == 'mae':
        n = (x.shape[-1] // model.config.patch_size) ** 2
        kwargs['noise'] = torch.arange(n, device=DEVICE).float().expand(len(x), -1)
    return model(pixel_values=x, **kwargs).last_hidden_state[:, 0]

def features(kind, view, split):
    path = ROOT / f'features_v1_{kind}_{view}_{split}.npz'
    if path.exists():
        with np.load(path) as f:
            return f['X'], f['y']
    imgs, y, ids = data(view, split)
    model, proc = backbone(kind)
    model.eval()
    with torch.inference_mode():
        X = np.concatenate([encode(model, proc, imgs[i:i+16], kind).cpu().numpy()
                            for i in range(0, len(y), 16)])
    np.savez_compressed(path, X=X, y=y, ids=ids)
    return X, y

def metrics(y, pred):
    return dict(balanced_accuracy=float(balanced_accuracy_score(y, pred)),
                macro_f1=float(f1_score(y, pred, average='macro', zero_division=0)))

def probe(X, y, C=1.):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000)).fit(X, y)

def tune(mode, epochs=2):
    from torch import nn
    from peft import LoraConfig, get_peft_model
    seed()
    model, proc = backbone('dino')
    if mode == 'lora':
        model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8,
                               target_modules=['query','value'], bias='none'))
    elif mode == 'last_block':
        model.requires_grad_(False)
        model.encoder.layer[-1].requires_grad_(True)
    else:
        raise ValueError(mode)
    head = nn.Linear(model.config.hidden_size, 11).to(DEVICE)
    params = [p for p in list(model.parameters()) + list(head.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=0.0001)
    imgs, y, _ = data('axial','train')
    val, vy, _ = data('axial','val')
    rows = []
    for epoch in range(epochs):
        model.train()
        for ix in torch.randperm(len(y)).split(16):
            z = encode(model, proc, imgs[ix.numpy()], 'dino')
            loss = nn.functional.cross_entropy(head(z), torch.as_tensor(y[ix.numpy()], device=DEVICE).long())
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([head(encode(model, proc, val[i:i+16],'dino')).argmax(1).cpu().numpy()
                                   for i in range(0,len(vy),16)])
        rows.append(dict(mode=mode, epoch=epoch+1, trainable=sum(p.numel() for p in params), **metrics(vy,pred)))
    return rows
