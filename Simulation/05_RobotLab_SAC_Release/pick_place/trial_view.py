"""Two-camera frames shared by evaluation and recording."""
import cv2
import mujoco
import numpy as np

from .judge import Stage


def _text(image, text, origin, scale=0.8, color=(255, 255, 255), thickness=2):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def _camera(lookat, distance, azimuth, elevation):
    camera = mujoco.MjvCamera()
    camera.lookat[:] = lookat
    camera.distance = distance
    camera.azimuth = azimuth
    camera.elevation = elevation
    return camera


def trial_cameras():
    return (_camera((.32, 0, .025), .40, 0, -89.9),
               _camera((.33, 0, .032), .35, 116, -19))


def trial_frame(environment, info, cameras, trial, count, seed):
    frame = np.zeros((328, 800, 3), dtype=np.uint8)
    for i, camera in enumerate(cameras):
        frame[48:, i*400:(i+1)*400] = environment.render_view(camera)[:, :, ::-1]
    judge = info["judge"]
    stage = info["termination_reason"] or Stage(info["stage"]).name
    _text(frame, f"Trial {trial:02d}/{count}   Seed {seed}   "
          f"Physics {info['sim_time']:.2f} s   {stage}", (12, 20), .55)
    _text(frame, f"Lift {int(judge['lifted'])}   Carried {int(judge['carried'])}   "
          f"Released in goal {judge['hold_time']:.2f} s", (12, 42), .55)
    note = f"Goal: {'IN' if judge['in_goal'] else 'OUT'} {judge['goal_overrun_mm']:.2f} mm"
    if judge['first_goal_exit_s'] is not None:
        note += f" | first exit {judge['first_goal_exit_s']:.2f} s"
    _text(frame, note, (410, 42), .48)
    return frame
