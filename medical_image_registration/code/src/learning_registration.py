# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Compact VoxelMorph-inspired CNN and attention-assisted dense registration."""

from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from registration_config import (EPOCHS, LR, SMOOTH_WEIGHT, MAX_DISPLACEMENT,
                                 protocol, seed_everything)
from registration_data import load_case
from registration_geometry import dice, warp

# =================== 01. Differentiable Pullback Sampling ====================
def torch_warp(moving, field):
    """Inputs [B,1,D,H,W] and [B,3,D,H,W]; offsets in z,y,x voxels."""
    d,h,w = moving.shape[2:]
    z,y,x = torch.meshgrid(
        torch.arange(d, device=moving.device, dtype=moving.dtype),
        torch.arange(h, device=moving.device, dtype=moving.dtype),
        torch.arange(w, device=moving.device, dtype=moving.dtype), indexing="ij")
    grid = torch.stack((z,y,x),dim=0)[None] + field
    grid = torch.stack((2*grid[:,2]/(w-1)-1, 2*grid[:,1]/(h-1)-1,
                        2*grid[:,0]/(d-1)-1),dim=-1)
    return F.grid_sample(moving,grid,mode="bilinear",padding_mode="zeros",
                         align_corners=True)

def similarity_loss(fixed, warped):
    a = fixed.flatten(1)
    b = warped.flatten(1)
    a = a-a.mean(1,keepdim=True)
    b = b-b.mean(1,keepdim=True)
    return 1-F.cosine_similarity(a,b,dim=1,eps=1e-8).mean()

def smoothness(field, spacing_xyz):
    # Physical derivative of displacement along local orthogonal grid axes.
    spacing = field.new_tensor(np.asarray(spacing_xyz)[::-1].copy())
    physical = field*spacing[None,:,None,None,None]
    terms = [torch.diff(physical,dim=axis+2).square().mean()/spacing[axis].square()
             for axis in range(3)]
    return sum(terms)/3

# ================== 02. Compact Shared Encoder and Decoder ===================
def conv_block(cin,cout):
    return nn.Sequential(nn.Conv3d(cin,cout,3,padding=1),
                         nn.GroupNorm(4,cout),nn.LeakyReLU(.2),
                         nn.Conv3d(cout,cout,3,padding=1),
                         nn.GroupNorm(4,cout),nn.LeakyReLU(.2))

class DenseRegistration(nn.Module):
    """Shared 3D U-Net-style model; optional coarse global token attention."""
    def __init__(self, attention=False):
        super().__init__()
        self.attention = attention
        self.enc1 = conv_block(2,8)
        self.enc2 = conv_block(8,16)
        self.enc3 = conv_block(16,32)
        self.pool = nn.AvgPool3d(2)
        if attention:
            self.position = nn.Parameter(torch.zeros(1,64,32))
            layer = nn.TransformerEncoderLayer(
                d_model=32,nhead=4,dim_feedforward=64,dropout=0.,
                batch_first=True,norm_first=True)
            self.transformer = nn.TransformerEncoder(layer,num_layers=2)
        self.dec2 = conv_block(48,16)
        self.dec1 = conv_block(24,8)
        self.flow = nn.Conv3d(8,3,3,padding=1)
        nn.init.zeros_(self.flow.weight)
        nn.init.zeros_(self.flow.bias)

    def forward(self, fixed, moving):
        a = self.enc1(torch.cat((fixed,moving),dim=1))
        b = self.enc2(self.pool(a))
        c = self.enc3(self.pool(b))
        if self.attention:
            # 4x4x4 coarse tokens; not the published TransMorph architecture.
            pooled = F.adaptive_avg_pool3d(c,(4,4,4))
            tokens = pooled.flatten(2).transpose(1,2)+self.position
            tokens = self.transformer(tokens).transpose(1,2).reshape(
                c.shape[0],32,4,4,4)
            c = c+F.interpolate(tokens,size=c.shape[2:],mode="trilinear",
                                align_corners=True)
        c = F.interpolate(c,size=b.shape[2:],mode="trilinear",align_corners=True)
        c = self.dec2(torch.cat((c,b),dim=1))
        c = F.interpolate(c,size=a.shape[2:],mode="trilinear",align_corners=True)
        c = self.dec1(torch.cat((c,a),dim=1))
        return MAX_DISPLACEMENT*torch.tanh(self.flow(c))

def build_model(name):
    if name not in ("cnn_dense","attention_dense"):
        raise ValueError(name)
    return DenseRegistration(attention=name=="attention_dense")

def tensors(case,device):
    return tuple(torch.from_numpy(case[k]).float()[None,None].to(device)
                 for k in ("fixed","moving"))

@torch.inference_mode()
def predict_field(model,case,device):
    model.eval()
    fixed,moving = tensors(case,device)
    return model(fixed,moving)[0].cpu().numpy()

# ============= 03. Image-Only Training and Validation Selection ==============
def fit_model(name,cache,train_rows,val_rows,device):
    seed_everything()
    model = build_model(name).to(device)
    optimiser = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    rng = np.random.default_rng(17)
    checkpoint = cache/"checkpoints"/f"{name}.pt"
    history = []
    best = -np.inf
    for epoch in range(1,EPOCHS+1):
        model.train()
        started = perf_counter()
        losses = []
        for index in rng.permutation(len(train_rows)):
            case = load_case(cache,train_rows[int(index)])
            fixed,moving = tensors(case,device)
            optimiser.zero_grad(set_to_none=True)
            field = model(fixed,moving)
            aligned = torch_warp(moving,field)
            sim = similarity_loss(fixed,aligned)
            reg = smoothness(field,case["spacing_xyz"])
            loss = sim+SMOOTH_WEIGHT*reg
            if not torch.isfinite(loss):
                raise ValueError("Non-finite registration loss.")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimiser.step()
            losses.append([loss.item(),sim.item(),reg.item()])
        if str(device).startswith("cuda"):
            torch.cuda.synchronize()
        elapsed = perf_counter()-started
        scores = []
        for row in val_rows:
            case = load_case(cache,row)
            field = predict_field(model,case,device)
            scores.append(dice(case["fixed_mask"], warp(case["moving_mask"],field,0)>0))
        mean_dice = float(np.mean(scores))
        loss,sim,reg = np.mean(losses,axis=0)
        history.append({"model":name,"epoch":epoch,"train_loss":loss,
                        "train_similarity_loss":sim,"train_smoothness":reg,
                        "validation_dice":mean_dice,"training_seconds":elapsed})
        print(name,epoch,"Validation Dice:",round(mean_dice,4))
        if mean_dice > best:
            best = mean_dice
            temporary = checkpoint.with_suffix(".tmp")
            torch.save({"model":name,"protocol":protocol(),"epoch":epoch,
                        "state_dict":model.state_dict()},temporary)
            temporary.replace(checkpoint)
    if not np.isfinite(best):
        raise RuntimeError("No Validation checkpoint was selected.")
    del model,optimiser
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return pd.DataFrame(history)

def restore_model(name,cache,device):
    path = cache/"checkpoints"/f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Run Notebook 03 or restore {path}.")
    saved = torch.load(path,map_location="cpu",weights_only=True)
    if saved["model"] != name or saved["protocol"] != protocol():
        raise ValueError("Checkpoint protocol differs from current study.")
    model = build_model(name)
    model.load_state_dict(saved["state_dict"])
    return model.to(device).eval()

def score_model(model,case,device):
    started = perf_counter()
    field = predict_field(model,case,device)
    return field,perf_counter()-started
