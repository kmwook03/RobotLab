"""Learn a temporal sensor encoder and export just its numeric parameters."""
import argparse
from pathlib import Path
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from .direct_actor import PHASES
from .learned_memory import teacher_features, tree_features,direction_design


def sparse_pose(design,target,weight):
    """Prefer simpler sensor-to-pose fits when their training RMS differs by less than 0.05 mm."""
    gram=(design.T*weight.T)@design
    cross=(design.T*weight.T)@target
    total=float(weight.sum())
    output=np.zeros_like(cross)
    for axis,scale in enumerate((.115,.12,.04)):
        def fit(cols):
            g=gram[np.ix_(cols,cols)]
            c=cross[cols,axis]
            b=np.linalg.lstsq(g,c,rcond=1e-9)[0]
            return b,float(b@g@b-2*b@c)
        cols=list(range(design.shape[1]))
        b,original=fit(cols)
        while len(cols)>1:
            choices=[]
            for col in cols[:-1]:
                trial=[i for i in cols if i!=col]
                v,loss=fit(trial)
                choices.append((loss,trial,v))
            loss,trial,v=min(choices,key=lambda a:a[0])
            if loss-original>total*(.00005/scale)**2: break
            cols,b=trial,v
        output[cols,axis]=b
    return output


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--split-distance',action='store_true')
    p.add_argument('--robust-pose',action='store_true',help='Fit pose heads on unsaturated sensor samples with robust regression')
    p.add_argument('--sparse-pose',action='store_true',help='Remove redundant sensor inputs from robust pose fits')
    a=p.parse_args()
    if a.output.exists(): raise FileExistsError(a.output)
    inputs,poses,labels,priors,axes=[],[],[],[],[]
    for d in a.data:
        for file in sorted(d.glob('batch_*.npz')):
            with np.load(file) as block:
                y=np.array([PHASES.index(s) for s in block['phase']])
                prev,_=teacher_features(y,block['lengths'])
                priors.append(prev)
                inputs.append(block['observation'][:,:52].astype(np.float32))
                labels.append(y)
                if 'opening_axis' in block: axes.append(block['opening_axis'])
                poses.append((block['pose']-np.array([.315,0,.04]))/np.array([.115,.12,.04]))
    x=np.concatenate(inputs); priors=np.concatenate(priors); y=np.concatenate(labels); poses=np.concatenate(poses)
    extra={}
    parts=[x[:,6:9],x[:,10:13]]
    if axes:
        directions=np.concatenate(axes)
        if len(directions)!=len(y):raise ValueError('Mixed jaw-axis training targets')
        projection=np.random.default_rng(39).normal(0,2.2,(5,32)).astype(np.float32)
        sample=direction_design(x[::5,:5],projection).astype(np.float64)
        mapping=np.linalg.solve(sample.T@sample+.001*np.eye(sample.shape[1]),sample.T@directions[::5]).astype(np.float32)
        estimated=direction_design(x[:,:5],projection)@mapping
        print('Joint-to-jaw RMS:',np.sqrt(np.mean((estimated[1::5]-directions[1::5])**2)),flush=True)
        parts.append(estimated)
        extra=dict(jaw_projection=projection,jaw_map=mapping)
    coords=np.column_stack((*parts,np.ones(len(y))))
    affine=[]
    for mode in range(len(PHASES)):
        keep=y==mode
        if a.robust_pose or a.sparse_pose:
            valid=keep & (np.abs(x[:,6:9]).max(axis=1)<.998) & (np.abs(x[:,10:13]).max(axis=1)<.998)
            if valid.sum()>100:keep=valid
        a1=coords[keep]
        target=poses[keep]
        weights=np.ones((len(target),1))
        for _ in range(5 if a.robust_pose or a.sparse_pose else 1):
            weighted=a1.T*weights.T
            coeff=np.linalg.solve(weighted@a1+np.eye(coords.shape[1])*.0001,weighted@target)
            # Downweight poses whose physical targets cannot be reconstructed from clipped observations.
            error=np.abs((a1@coeff-target)*[.115,.12,.04]).max(axis=1,keepdims=True)
            weights=np.minimum(1.,.0001/np.maximum(error,1e-10))
        affine.append(sparse_pose(a1,target,weights) if a.sparse_pose else coeff)
    affine=np.asarray(affine,dtype=np.float32)
    features=tree_features(x,priors,affine,extra or None,a.split_distance)
    if a.split_distance:
        extra['split_distance']=np.array(True)
    if a.robust_pose or a.sparse_pose:
        extra['robust_pose']=np.array(True)
    classifier=DecisionTreeClassifier(max_depth=23,min_samples_leaf=3,random_state=317)
    classifier.fit(features,y)
    tree=classifier.tree_
    np.savez(a.output,affine=affine,left=tree.children_left,right=tree.children_right,
             columns=tree.feature,threshold=tree.threshold,
             values=classifier.classes_[tree.value[:,0].argmax(axis=1)],**extra)
    print('Examples',len(y),'nodes',tree.node_count,'training label accuracy',classifier.score(features,y),flush=True)


if __name__=='__main__':main()
