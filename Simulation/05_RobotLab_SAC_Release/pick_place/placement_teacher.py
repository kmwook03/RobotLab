"""Privileged teacher for demonstration collection only. Deployment uses the SAC actor."""
import numpy as np

from .scripted import ScriptedPickPlace


class PlacementTeacher(ScriptedPickPlace):
    def __init__(self, env, approach_x=-0.003, release_x=-0.006, speed=0.75, sensor_only=False, short_retreat=False, retry_steps=55, axial=0., jaw_bias=0., grasp_jaw=0., grasp_z=0.):
        super().__init__(env)
        self.approach_x = approach_x
        self.release_x = release_x
        self.speed = speed
        self.sensor_only=sensor_only
        self.short_retreat=short_retreat
        self.retry_steps=retry_steps
        self.axial=axial
        self.jaw_bias=jaw_bias
        self.grasp_jaw=grasp_jaw
        self.grasp_z=grasp_z

    def __call__(self, obs=None):
        e = self.env
        hand = e.controller.grasp_point()
        cube = e.cube_estimate().xyz if self.sensor_only else e.scene.cube_position()
        rest = e.scene.surface_z + e.scene.cube_half[2]
        goal = e._goal_xyz[:2] + [self.release_x, 0.]
        if self.jaw_bias or self.grasp_jaw:
            rotation=e.scene.data.site_xmat[e.scene.eef_site].reshape(3,3)
            opening=(e.scene.base_rotation().T@rotation@e.controller._closing_local)[:2]
            goal+=self.jaw_bias*opening
        self.counter += 1
        stage = self.phase
        def advance(next_phase):
            self.phase, self.counter = next_phase, 0
        close = stage in ('close','lift','carry','lower')
        if stage == 'hover' or stage == 'descend':
            target = np.r_[cube[:2] + [self.approach_x,0], 0.048 if stage=='hover' else rest+self.grasp_z]
            if self.grasp_jaw: target[:2]+=self.grasp_jaw*opening
            if self.axial:
                axis=e.controller.approach_axis()
                height=target[2] if stage=='hover' else max(rest,hand[2]-.006)
                target[:2]-=self.axial*axis[:2]/max(.4,-axis[2])*max(0.,height-rest)
            if (np.linalg.norm(target-hand)<0.0035 and self.counter>6) or self.counter>45:
                advance('descend' if stage=='hover' else 'close')
        elif stage == 'close':
            target = hand
            if self.counter >= 11:
                advance('lift')
        elif stage == 'lift':
            target = np.r_[hand[:2], 0.047]
            if self.counter>9 and cube[2]<rest+0.003 and hand[2]>rest+0.024:
                advance('recover')
            elif hand[2]>0.041 or self.counter>28:
                advance('carry')
        elif stage == 'carry' or stage == 'lower':
            # Correct the measured cube offset throughout transport and descent.
            target = hand + np.r_[goal-cube[:2], (0.034 if stage=='carry' else rest+0.001)-cube[2]]
            if cube[2]<rest+0.002 and np.linalg.norm(hand[:2]-cube[:2])>0.035:
                advance('recover')
            elif stage=='carry' and (np.linalg.norm(goal-cube[:2])<0.003 or self.counter>70):
                advance('lower')
            elif stage=='lower' and ((cube[2]<rest+0.004 and np.linalg.norm(goal-cube[:2])<0.004 and self.counter>6) or self.counter>45):
                advance('release')
        elif stage=='release':
            target=hand
            if self.counter>=9:
                advance('retreat')
        elif stage=='recover':
            target=np.r_[hand[:2],0.055]
            if self.counter>12:
                advance('hover')
        else:
            target=np.r_[hand[:2]+[-0.016,0],0.060]
            if self.short_retreat:
                target=np.r_[e._goal_xyz[:2]-[.048,0],.060]
            outside=np.linalg.norm(cube[:2]-e._goal_xyz[:2])>.010
            if self.counter>55 or (self.counter>self.retry_steps and outside):
                advance('hover')
        self.target_xyz = target.copy()
        a=self._move(target,hand,close)
        a[:3]=np.clip(a[:3],-self.speed,self.speed)
        return a
