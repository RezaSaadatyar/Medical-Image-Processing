# ==================== Presented by: Reza Saadatyar (2026) ====================
"""Classical segmentation methods and explicitly non-oracle seeds."""

import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, segmentation, feature

# ============== 01. Image-derived foreground and seed proposals ==============
def classical_masks(image):
    """2D teaching baselines; no reference-mask input.

    Graph cut uses unary intensity costs and contrast-sensitive Potts edges.
    Region growing seed is an image maximum after smoothing; it can fail.
    """
    import maxflow
    x=np.asarray(image,float)
    if x.ndim!=2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite scalar image.")
    smooth=filters.gaussian(x,sigma=1,preserve_range=True)
    t=filters.threshold_otsu(smooth)
    threshold=smooth>t
    seed=np.unravel_index(np.argmax(smooth),smooth.shape)
    region=segmentation.flood(smooth,seed,tolerance=.20,connectivity=1)
    distance=ndi.distance_transform_edt(threshold)
    peaks=feature.peak_local_max(distance,min_distance=5,labels=threshold.astype(int))
    markers=np.zeros(x.shape,int)
    for i,p in enumerate(peaks,1):
        markers[tuple(p)]=i
    labels=segmentation.watershed(-distance,markers,mask=threshold) if len(peaks) else np.zeros_like(markers)
    # Unary costs: source side foreground; sink side background.
    p=1/(1+np.exp(-12*(smooth-t)))
    p=np.clip(p,1e-6,1-1e-6)
    graph=maxflow.Graph[float]()
    nodes=graph.add_grid_nodes(x.shape)
    graph.add_grid_tedges(nodes,-np.log(1-p),-np.log(p))
    for axis in (0,1):
        left=[slice(None),slice(None)]; right=left.copy()
        left[axis]=slice(None,-1);right[axis]=slice(1,None)
        l,r=tuple(left),tuple(right)
        weight=.8*np.exp(-((smooth[l]-smooth[r])/.12)**2)
        for u,v,w in zip(nodes[l].ravel(),nodes[r].ravel(),weight.ravel()):
            graph.add_edge(int(u),int(v),float(w),float(w))
    graph.maxflow()
    cut=~graph.get_grid_segments(nodes)
    active=segmentation.morphological_chan_vese(smooth,num_iter=25,
                                               init_level_set=threshold.astype(int)).astype(bool)
    cleaned=morphology.binary_closing(morphology.binary_opening(threshold,morphology.disk(1)),morphology.disk(2))
    return {"otsu":threshold,"region_growing":region,"watershed":labels>0,
            "graph_cut":cut,"active_contour":active,"morphology":cleaned},labels

