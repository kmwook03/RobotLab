"""Causal learned memory for the direct actor, inferred only from sensors and elapsed time."""
import numpy as np

MODE_COUNT=9
SCALES=np.array([10.,40.,120.],np.float32)


def mode_features(mode,age):
    vec=np.zeros(MODE_COUNT+3,np.float32)
    if mode>=0:vec[mode]=1.
    vec[-3:]=2*np.minimum(age/SCALES,1)-1
    return vec


def direction_design(q,projection):
    projected=q@projection
    return np.column_stack((q,np.cos(projected),np.sin(projected),np.ones(len(q),dtype=np.float32)))


LANDING_SENSORS=(4,5,13,14,15,16,17)


def landing_features(obs,center,spread):
    z=np.clip((obs[:,LANDING_SENSORS]-center)/spread,-3,3)
    i,j=np.triu_indices(len(LANDING_SENSORS))
    return np.column_stack((np.ones(len(z)),z,z[:,i]*z[:,j]))


def tree_features(obs,prior,affine,jaw=None,split_distance=False):
    # Use the previous sample, since the memory transition follows the last control period.
    one=np.asarray(obs).ndim==1
    obs=np.atleast_2d(obs)
    prior=np.atleast_2d(prior)
    prev=obs[:,26:52]
    cols=[prev[:,6:9],prev[:,10:13]]
    if jaw is not None:
        cols.append(direction_design(prev[:,:5],jaw['jaw_projection'])@jaw['jaw_map'])
    xyz=np.column_stack((*cols,np.ones(len(prev),dtype=np.float32)))
    modes=prior[:,:9].argmax(axis=1)
    target=np.einsum('bi,bij->bj',xyz,affine[modes])
    if jaw is not None and 'landing_weights' in jaw:
        basis=landing_features(prev,jaw['landing_center'],jaw['landing_spread'])
        xy=np.einsum('bi,bij->bj',basis,jaw['landing_weights'][modes])
        target[:,:2]+=np.clip(xy,-5.,5.)/[115.,120.]
    error=(target-prev[:,6:9])*np.array([.115,.12,.04],dtype=np.float32)
    current_error=np.linalg.norm(error,axis=1)
    grasp_distance=np.linalg.norm(prev[:,15:18],axis=1)
    goal_distance=np.linalg.norm(prev[:,18:20],axis=1)
    features=np.column_stack((prior,prev[:,:22],error,current_error,grasp_distance,goal_distance))
    if split_distance:
        features=np.column_stack((features,np.linalg.norm(error[:,:2],axis=1),
                                  np.linalg.norm((prev[:,6:8]-prev[:,10:12])*[.115,.12],axis=1)))
    return features[0] if one else features



class LearnedMemory:
    def __init__(self,weights):
        self.weights=weights
        self.reset()

    def reset(self):
        self.mode=-1
        self.age=0

    def append(self,observation):
        w=self.weights
        age = self.age
        if self.mode >= 0 and "duration_rates" in w:
            age *= w["duration_rates"][self.mode]
        prior = mode_features(self.mode, age)
        if 'affine' in w:
            features=tree_features(observation,prior,w['affine'],w if 'jaw_map' in w else None,
                                   'split_distance' in w)
            node=0
            while w['left'][node]>=0:
                node=(w['left'][node] if features[w['columns'][node]]<=w['threshold'][node] else w['right'][node])
            mode=int(w['values'][node])
        else:
            x=np.concatenate((observation,prior))
            x=np.maximum(w['0.weight']@x+w['0.bias'],0)
            x=np.maximum(w['2.weight']@x+w['2.bias'],0)
            mode=int(np.argmax(w['4.weight']@x+w['4.bias']))
        self.age=self.age+1 if mode==self.mode else 1
        self.mode=mode
        return np.concatenate((observation,mode_features(self.mode,self.age)))


def teacher_features(labels,lengths):
    prior,following=[],[]
    offset=0
    for n in lengths:
        mode=-1
        age=0
        for new in labels[offset:offset+n]:
            prior.append(mode_features(mode,age))
            age=age+1 if new==mode else 1
            mode=new
            following.append(mode_features(mode,age))
        offset+=n
    assert len(labels)==offset
    return np.stack(prior),np.stack(following)
