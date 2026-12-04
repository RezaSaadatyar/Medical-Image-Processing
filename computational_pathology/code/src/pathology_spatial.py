# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Sparse region-aware spatial graphs and donor-preserving statistics."""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# =============== 01. Graph Construction and Spatial Statistics ===============

def spatial_edges(table, radius=None, k=None):
    """Directed symmetric graph, using micrometres and same donor/slide/region."""
    required=["donor_id","slide_id","region_id","x_um","y_um"]
    if table[required].isna().any().any() or not np.isfinite(table[["x_um","y_um"]]).all().all():
        raise ValueError("Physical positions and parent identifiers required.")
    if (radius is None)==(k is None):
        raise ValueError("Specify exactly one of radius or k.")
    if radius is not None and radius <= 0 or k is not None and k < 1:
        raise ValueError("Positive radius/k required.")
    edges=set()
    for _, g in table.reset_index(drop=True).groupby(required[:3],sort=False):
        ids=g.index.to_numpy()
        xy=g[required[3:]].to_numpy(float)
        tree=cKDTree(xy)
        if radius is not None:
            pairs=tree.query_pairs(radius)
        else:
            _, indices=tree.query(xy,k=min(k+1,len(xy)))
            indices=np.asarray(indices).reshape(len(xy),-1)
            pairs={(i,int(j)) for i,js in enumerate(indices) for j in js if i!=j}
        for a,b in pairs:
            edges.update([(int(ids[a]),int(ids[b])),(int(ids[b]),int(ids[a]))])
    return np.array(sorted(edges),dtype=np.int64).reshape(-1,2).T


def diversity(labels):
    _, counts=np.unique(labels,return_counts=True)
    p=counts/counts.sum() if len(counts) else counts
    return float(-(p*np.log(p)).sum()) if len(p) else np.nan


def moran_i(values, edge_index):
    """Binary directed edge weights; isolates retained in global mean/denominator."""
    x=np.asarray(values,float)
    e=np.asarray(edge_index,int)
    z=x-x.mean()
    if not e.shape[1] or not np.dot(z,z):
        return np.nan
    return float(len(x)/e.shape[1]*(z[e[0]]*z[e[1]]).sum()/np.dot(z,z))


def same_type_fraction(labels, edge_index):
    return float(np.mean(np.asarray(labels)[edge_index[0]] ==
                         np.asarray(labels)[edge_index[1]])) if edge_index.shape[1] else np.nan


def spatial_null(table, edges, repetitions=199, seed=17):
    """Shuffle phenotype labels only inside each donor/slide/region."""
    table=table.reset_index(drop=True)
    labels=table.phenotype.to_numpy()
    observed=same_type_fraction(labels,edges)
    groups=list(table.groupby(["donor_id","slide_id","region_id"]).indices.values())
    rng=np.random.default_rng(seed)
    samples=[]
    for _ in range(repetitions):
        shuffled=labels.copy()
        for idx in groups:
            shuffled[idx]=rng.permutation(labels[idx])
        samples.append(same_type_fraction(shuffled,edges))
    samples=np.asarray(samples)
    p=(1+np.sum(samples>=observed))/(1+len(samples)) if np.isfinite(observed) else np.nan
    return dict(observed=observed,null_mean=float(np.mean(samples)),p_upper=p),samples


# ================== 02. Independent Synthetic Tissue Niches ==================

def synthetic_niches(seed=17, donors=30, cells=48):
    """One synthetic specimen per donor; label describes generated spatial pattern."""
    rng=np.random.default_rng(seed)
    rows=[]
    for i in range(donors):
        target=i%2
        xy=rng.uniform(0,100,(cells,2))
        phenotype=(xy[:,0]>50).astype(int) if target else rng.permutation(np.arange(cells)%2)
        split="train" if i<donors*3//5 else "val" if i<donors*4//5 else "test"
        for j,(x,y) in enumerate(xy):
            rows.append(dict(donor_id=f"synthetic-{i:03d}",slide_id=f"s{i}",
                             region_id="r0",cell_id=f"c{i}-{j}",x_um=x,y_um=y,
                             phenotype=int(phenotype[j]),area_um2=float(rng.uniform(15,35)),
                             split=split,target=target,provenance="synthetic"))
    return pd.DataFrame(rows)
