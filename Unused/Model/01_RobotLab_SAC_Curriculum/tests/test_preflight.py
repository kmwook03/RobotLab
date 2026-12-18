"""현장 점검(preflight)의 판정 함수 (ROS 없음)."""

from pathlib import Path

import numpy as np

from pick_place.preflight import (Report, check_calibration_file, check_camera, check_gripper_params, check_joints,
                                  check_policy_file, check_publishers)

POLICIES = Path(__file__).resolve().parents[3] / "Doc/01_RobotLab_SAC_Curriculum/policies"
READY = np.array([-0.0031, -0.7548, 1.1268, 0.5076, 0.0, 0.6])
RANGE = np.array([[-1.92, 1.92], [-1.75, 1.75], [-1.69, 1.69], [-1.66, 1.66], [-2.74, 2.84], [-0.17, 1.75]])


def levels(report):
    return {i["name"]: i["level"] for i in report.items}


def test_known_policy_passes_and_missing_fails(tmp_path):
    r = Report()
    check_policy_file(r, POLICIES / "asym_s13_v1_policy_best.zip")
    check_policy_file(r, tmp_path / "none.zip")
    assert r.items[0]["level"] == "PASS" and r.items[1]["level"] == "FAIL"


def test_joint_checks():
    r = Report()
    check_joints(r, READY, 20.0, True, 0.05, RANGE, READY, 0.6, 0.01)
    assert r.verdict == "PASS"
    bad = READY.copy()
    bad[1] = 2.0                      # 범위 밖
    bad[5] = 0.3                      # 그리퍼 닫힘
    r = Report()
    check_joints(r, bad, 5.0, False, None, RANGE, READY, 0.6, None)
    lv = levels(r)
    assert lv["관절 범위"] == lv["그리퍼 effort"] == lv["/joint_states 주기"] == "FAIL"
    assert lv["그리퍼 열림"] == lv["준비 자세"] == "WARN"


def test_two_joint_state_publishers_fail():
    r = Report()
    check_publishers(r, 2, 0)
    assert r.verdict == "FAIL"


def test_camera_checks():
    r = Report()
    check_camera(r, 40, 38, 15.0, 0.1, np.array([0.30, 0.0]))
    assert r.verdict == "PASS"
    r = Report()
    check_camera(r, 40, 30, 0.0, None, None)          # 검출은 되는데 pose 없음 (보정 없음)
    assert levels(r)["/vision/cube/pose"] == "FAIL"
    r = Report()
    check_camera(r, 0, 0, 0.0, None, None)
    assert levels(r)["검출기"] == "FAIL"
    r = Report()
    check_camera(r, 40, 40, 15.0, 3.0, np.array([0.40, 0.1]))   # 시계 어긋남, 시작 범위 밖
    assert levels(r)["카메라 시각"] == "FAIL" and levels(r)["큐브 위치"] == "WARN"


def test_calibration_file_rms(tmp_path):
    good, bad = tmp_path / "good.yaml", tmp_path / "bad.yaml"
    good.write_text("rms_error_m: 0.0012\npoints: []\n")
    bad.write_text("rms_error_m: 0.030\npoints: []\n")
    r = Report()
    check_calibration_file(r, good)
    check_calibration_file(r, bad)
    check_calibration_file(r, None)
    assert [i["level"] for i in r.items] == ["PASS", "FAIL", "WARN"]


def test_unmeasured_gripper_params_fail():
    r = Report()
    check_gripper_params(r, 0.0, 1.0, "effort")
    assert [i["level"] for i in r.items] == ["FAIL", "FAIL"]
    r = Report()
    check_gripper_params(r, -0.27, -0.01, "effort")
    assert r.verdict == "PASS"
