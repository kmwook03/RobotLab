"""Fit the direct actor's landing correction on labelled simulation rollouts."""
import numpy as np
from .learned_memory import LANDING_SENSORS, landing_features

def fit(sensors,errors,train):
    inp=sensors[train][:,LANDING_SENSORS]
    center=np.median(inp,axis=0).astype(np.float32)
    spread=np.maximum(np.std(inp,axis=0),.015).astype(np.float32)
    x=landing_features(sensors,center,spread)
    good=train & (np.max(abs(errors),axis=1)<40.)
    d=x[good]
    target=-errors[good]
    w=np.ones((len(d),1))
    for _ in range(4):
        lhs=d.T*w.T
        coeff=np.linalg.solve(lhs@d+10.*np.eye(d.shape[1]),lhs@target)
        residual=np.linalg.norm(d@coeff-target,axis=1,keepdims=True)
        w=np.minimum(1,5./np.maximum(.001,residual))
    return center,spread,coeff.astype(np.float32),x@coeff
