"""Small, reproducible DP-SGD + input-transformation feasibility experiment.

The DP mechanism is implemented explicitly: per-example gradients, L2 clipping,
Gaussian noise on the summed gradients, and fixed-size minibatch sampling.
Privacy accounting uses Opacus' RDP accountant under its Poisson-sampling model;
this is a conservative modelling mismatch because the loader uses fresh random
fixed-size batches each step. See README.md for limitations.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from opacus.accountants import RDPAccountant
from torch.func import functional_call, grad, vmap
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, 5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(8, 16, 3, stride=2, padding=1)
        self.fc = nn.Linear(16 * 7 * 7, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        return self.fc(x.flatten(1))


def seed_all(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def rotate_batch(x: torch.Tensor, degrees: float, generator: torch.Generator):
    angles = (torch.rand(len(x), generator=generator) * 2 - 1) * degrees
    rad = angles * math.pi / 180
    theta = torch.zeros(len(x), 2, 3)
    theta[:, 0, 0], theta[:, 0, 1] = rad.cos(), -rad.sin()
    theta[:, 1, 0], theta[:, 1, 1] = rad.sin(), rad.cos()
    grid = F.affine_grid(theta, x.size(), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def transform_batch(x, kind, degrees, generator):
    if kind == "rotate": return rotate_batch(x, degrees, generator)
    if kind == "hflip":
        mask = torch.rand(len(x), generator=generator) < 0.5
        out = x.clone(); out[mask] = out[mask].flip(-1); return out
    return x


def load_data(root, n_train, n_test, seed):
    train = FashionMNIST(root, train=True, download=True, transform=ToTensor())
    test = FashionMNIST(root, train=False, download=True, transform=ToTensor())
    g = torch.Generator().manual_seed(seed)
    ti = torch.randperm(len(train), generator=g)[:n_train]
    vi = torch.randperm(len(test), generator=g)[:n_test]
    tx = torch.stack([train[int(i)][0] for i in ti]); ty = torch.tensor([train[int(i)][1] for i in ti])
    vx = torch.stack([test[int(i)][0] for i in vi]); vy = torch.tensor([test[int(i)][1] for i in vi])
    mean, std = tx.mean(), tx.std().clamp_min(1e-6)
    return (tx-mean)/std, ty, (vx-mean)/std, vy


def evaluate(model, x, y, batch=256):
    model.eval(); losses=[]; correct=0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            z=model(x[i:i+batch]); yy=y[i:i+batch]
            losses.append(F.cross_entropy(z, yy, reduction="none")); correct += (z.argmax(1)==yy).sum().item()
    losses=torch.cat(losses)
    return float(losses.mean()), correct/len(y), losses.numpy()


def auc_rank(member_scores, nonmember_scores):
    scores=np.r_[member_scores, nonmember_scores]; labels=np.r_[np.ones(len(member_scores)),np.zeros(len(nonmember_scores))]
    order=np.argsort(scores, kind="mergesort"); ranks=np.empty(len(scores),float); ranks[order]=np.arange(1,len(scores)+1)
    # ties get average ranks
    for val in np.unique(scores):
        idx=np.flatnonzero(scores==val)
        if len(idx)>1: ranks[idx]=ranks[idx].mean()
    n1=labels.sum(); n0=len(labels)-n1
    return float((ranks[labels==1].sum()-n1*(n1+1)/2)/(n1*n0))


def per_sample_grads(model, x, y):
    params=dict(model.named_parameters()); buffers=dict(model.named_buffers())
    def loss_one(p,b,xi,yi):
        return F.cross_entropy(functional_call(model,(p,b),(xi.unsqueeze(0),)),yi.unsqueeze(0))
    return vmap(grad(loss_one), in_dims=(None,None,0,0), randomness="different")(params,buffers,x,y)


def flat_per_sample(gs): return torch.cat([g.flatten(1) for g in gs.values()],1)


def gradient_transform_diagnostic(model, x, y, degrees, generator):
    n=min(64,len(x)); xo=x[:n]; xt=rotate_batch(xo,degrees,generator)
    go=flat_per_sample(per_sample_grads(model,xo,y[:n])); gt=flat_per_sample(per_sample_grads(model,xt,y[:n]))
    cos=F.cosine_similarity(go,gt,dim=1)
    return {"paired_grad_cos_mean":float(cos.mean()),"paired_grad_cos_std":float(cos.std()),
            "orig_grad_norm_mean":float(go.norm(2,1).mean()),"rot_grad_norm_mean":float(gt.norm(2,1).mean())}


def run_group(name, initial_state, tx, ty, vx, vy, args):
    model=TinyCNN(); model.load_state_dict(initial_state); model.train()
    g=torch.Generator().manual_seed(args.seed+1000)
    dp=name.startswith("dp_"); kind="rotate" if name.endswith("rotate") else "hflip" if name.endswith("hflip") else "none"
    optimizer=torch.optim.SGD(model.parameters(),lr=args.lr,momentum=0.0)
    history=[]; norms_all=[]; clipped=0; seen=0; t0=time.time()
    for step in range(args.steps):
        idx=torch.randperm(len(tx),generator=g)[:args.batch_size]; x=transform_batch(tx[idx],kind,args.degrees,g); y=ty[idx]
        optimizer.zero_grad(set_to_none=True)
        if dp:
            gs=per_sample_grads(model,x,y)
            norms=torch.sqrt(sum(q.flatten(1).square().sum(1) for q in gs.values())+1e-12)
            factors=(args.max_grad_norm/norms).clamp(max=1.0); norms_all.extend(norms.detach().tolist())
            clipped += (norms>args.max_grad_norm).sum().item(); seen += len(x)
            for pname,p in model.named_parameters():
                summed=(gs[pname]*factors.view(-1,*([1]*(gs[pname].ndim-1)))).sum(0)
                noise=torch.randn(summed.shape,generator=g)*args.noise_multiplier*args.max_grad_norm
                p.grad=(summed+noise)/len(x)
        else:
            F.cross_entropy(model(x),y).backward()
        optimizer.step()
        if step==0 or (step+1)%args.eval_every==0 or step+1==args.steps:
            loss,acc,_=evaluate(model,vx,vy); history.append({"step":step+1,"test_loss":loss,"test_accuracy":acc})
    tr_loss,tr_acc,tr_losses=evaluate(model,tx,ty); te_loss,te_acc,te_losses=evaluate(model,vx,vy)
    n=min(len(tr_losses),len(te_losses)); mia=auc_rank(-tr_losses[:n],-te_losses[:n])
    result={"group":name,"test_accuracy":te_acc,"test_loss":te_loss,"train_accuracy":tr_acc,"train_loss":tr_loss,
            "mia_loss_auc":mia,"seconds":time.time()-t0,"steps":args.steps}
    if dp:
        a=np.asarray(norms_all); result.update({"grad_norm_mean":float(a.mean()),"grad_norm_median":float(np.median(a)),
            "grad_norm_p90":float(np.quantile(a,.9)),"clip_fraction":clipped/seen})
    return model,result,history


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--output",default="outputs/dp_transform_run_c8"); p.add_argument("--data-root",default="work/data")
    p.add_argument("--seed",type=int,default=20261106); p.add_argument("--n-train",type=int,default=2000); p.add_argument("--n-test",type=int,default=1000)
    p.add_argument("--batch-size",type=int,default=64); p.add_argument("--steps",type=int,default=80); p.add_argument("--eval-every",type=int,default=20)
    p.add_argument("--lr",type=float,default=.12); p.add_argument("--max-grad-norm",type=float,default=8.0); p.add_argument("--noise-multiplier",type=float,default=1.1)
    p.add_argument("--degrees",type=float,default=30.0); p.add_argument("--delta",type=float,default=1e-5)
    p.add_argument("--groups",nargs="+",default=["nonprivate","dp_original","dp_rotate","dp_hflip"])
    args=p.parse_args(); seed_all(args.seed); out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    tx,ty,vx,vy=load_data(args.data_root,args.n_train,args.n_test,args.seed)
    base=TinyCNN(); initial={k:v.detach().clone() for k,v in base.state_dict().items()}
    diag=gradient_transform_diagnostic(base,tx,ty,args.degrees,torch.Generator().manual_seed(args.seed+77))
    results=[]; histories={}
    for name in args.groups:
        print(f"Running {name}...",flush=True); _,r,h=run_group(name,initial,tx,ty,vx,vy,args); results.append(r); histories[name]=h; print(r,flush=True)
    q=args.batch_size/args.n_train; acct=RDPAccountant()
    for _ in range(args.steps): acct.step(noise_multiplier=args.noise_multiplier,sample_rate=q)
    privacy={"accountant":"Opacus RDPAccountant","sampling_assumption":"Poisson (training uses random fixed-size minibatches)",
             "adjacency":"add/remove one training record","sample_rate":q,"steps":args.steps,"noise_multiplier":args.noise_multiplier,
             "max_grad_norm":args.max_grad_norm,"delta":args.delta,"epsilon":acct.get_epsilon(delta=args.delta)}
    payload={"config":vars(args),"privacy":privacy,"gradient_direction_diagnostic":diag,"results":results,"history":histories}
    (out/"results.json").write_text(json.dumps(payload,indent=2),encoding="utf-8")
    keys=sorted(set().union(*(r.keys() for r in results)))
    with (out/"results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(results)
    print(json.dumps({"privacy":privacy,"diagnostic":diag},indent=2))


if __name__=="__main__": main()
