# 02 · SAC Release

**실물 실행은 [ONESHOT](../../ONESHOT.md)에서 02를 선택한다.** 기본 가중치는 `candidates/z12/policies/policy_z12_router90.zip`이다. ONESHOT은 Jetson의 `~/RobotLab/outputs/02`에 패키지와 12 mm용 설정·작업판·가중치를 함께 복사한다.

| 용도 | 정책 | 고정 복합 320회 |
|---|---|---:|
| 기본 · 초기 카메라 관측으로 SAC 선택 | `policy_z12_router90.zip` | 299/320 |
| 단일 SAC · 운반 속도 조정 | `policy_z12_speed90.zip` | 297/320 |

둘 다 기본 시드 10/10이다. 루트 policies/policy_best.zip과 원래 config는 0 mm 버전의 재현용이다. 재학습은 [Simulation README](../../Simulation/02_RobotLab_SAC_Release/README.md), 전체 비교는 [시험 기록](../../Doc/02_RobotLab_SAC_Release/z12_router90/README.md)을 참고한다.

## 추가 참고 · 현장 센서 연결

**실물 처짐 보정:** 실물 서보는 중력으로 목표보다 1~5° 처져 정책이 큐브에 닿기 전에 닫거나 들어 올리지 못한다. `robot_params.yaml`의 `sag_comp_gain`·`sag_comp_max_rad`로 보정한다(2026-12-12 값 0.3, 0.10 rad, 0이면 꺼짐). 근거와 시험 결과, 같은 날 바꾼 관절·그리퍼 영점은 [2026-12-12 실물 시험 기록](../../Doc/02_RobotLab_SAC_Release/field_20261212.md)에 있다.

아래 내용은 ONESHOT 2-4절에서 만들어진 Jetson 폴더에서 드라이버를 직접 연동하거나 보정 오차를 진단할 때 사용한다.

### 작업판 표시점으로 남은 XY·yaw 보정 오차 줄이기

기본 카메라 보정을 마친 후 작업판 여러 위치에서 비슷한 방향의 평행 이동·회전 오차가 남을 때 쓰는 선택 단계다. 렌즈 왜곡, 잘못된 축 방향이나 크게 틀어진 원근 보정은 먼저 카메라 보정 단계에서 확인한다.

1. 시작 영역과 목표 쪽을 포함해 넓게 분포한 표시점 여섯 곳의 실제 중심 XY(m)를 측정한다. 모터를 끈 상태에서 각 표시점의 카메라 검출 중심을 읽는다. 큐브 검출기를 사용한다면 큐브 중심을 표시점에 맞춰 놓고 같은 색상·조명에서 반복 측정한 평균 XY를 쓴다.
2. `~/RobotLab/outputs/02`에서 `nano board_landmarks.csv`로 파일을 만들고 첫 줄을 아래와 같이 입력한다. 이후 한 줄에 표시점 한 곳을 기록한다. `seen`은 기존 보정 이후 ROS가 보고한 좌표, `base`는 작업판에서 독립적으로 실측한 좌표다. 네 곳은 `fit`, 별도 두 곳은 `check`로 표시한다. 기준점들이 한 줄에 몰리지 않게 한다.

```text
split,seen_x_m,seen_y_m,base_x_m,base_y_m
```

3. 12 mm 설정을 적용한 모델 폴더에서 정책 가상환경을 활성화한다. 아래 명령은 방금 작성한 `board_landmarks.csv`가 있는 위치에서 실행한다. `check_before_rmse_mm`와 `check_after_rmse_mm`, 최대 오차를 비교해 별도로 둔 점에서도 오차가 줄었는지 확인한다. 회전·이동 보정으로 개선되지 않으면 표시점 대응과 기본 카메라 보정을 재확인한다.

```bash
source ~/RobotLab/field_setup.bash 02 &&
mkdir -p outputs &&
cal_dir=$(mktemp -d "$PWD/outputs/board_calibration_XXXXXXXX") &&
python -m pick_place.planar_calibration --landmarks board_landmarks.csv --out "$cal_dir/correction.json"  # 작업판 표시점으로 평면 회전·이동 추정 및 검사용 점의 오차 출력
python -m pick_place.check_field_replay --policy policies/policy_z12_router90.zip --calibrated-inputs  # 시뮬레이터에서 보정값을 거친 실측 입력과 기준 행동 비교
```

표시점 관측에 축별 표준편차 1 mm인 잡음을 넣은 시뮬레이션에서는 같은 보정 오차 배치에서 네 점을 사용한 후 310/320이 성공했다. 보정 전은 240/320이었다. 실제 장비에서는 검사용 점에서 직접 측정한 오차를 기준으로 판단한다.

`realpath "$cal_dir/correction.json"`으로 결과 파일의 절대 경로를 확인한다. 첫 명령의 오차 지표는 현장 표시점에 대한 결과이고, 두 번째 재생 검사는 코드가 생성한 보정 입력으로 정책의 동작을 확인하는 별도 시뮬레이션이다.

4. 검사용 표시점에서 오차 감소를 확인한 뒤, 아래 사용자 정의 Python 예제를 실행할 터미널에 보정 경로를 지정한다. ONESHOT의 기본 ROS 노드에는 이 변수가 자동 적용되지 않는다. WSL에서 만든 파일을 Jetson에서 사용한다면 먼저 그 파일을 Jetson에 복사한다. 다음 절의 Python 예제가 환경 변수로 지정한 파일을 읽는다. ROS 발행기에서 이미 같은 보정을 적용한다면 환경 변수를 비워 두어 변환이 한 번만 적용되게 한다. 카메라나 작업판을 옮겼다면 표시점을 다시 측정한다.

```bash
source ~/RobotLab/field_setup.bash 02 &&
IFS= read -r -p '드라이버가 실행되는 장비에서 correction.json의 절대 경로: ' correction &&
test -f "$correction" && export ROBOTLAB_BOARD_CALIBRATION="$correction"
```

### 실물에서 카메라와 관절 관측을 같은 정책에 연결하기

`pick_place.field_policy.FieldPolicy`는 배포 가중치에 저장된 카메라 필터 설정과 26개 관측값의 정규화 순서를 함께 불러온다. 팔이 움직인 뒤 영상이 도착해도 촬영 시각의 그리퍼 위치를 사용해 큐브 위치를 보정한다. ROS의 `/vision/cube/pose`에서 `header.frame_id`가 `base_link`인지 확인한다. 제어 시각과 영상의 `header.stamp`는 같은 기준 시계의 초로 전달한다.

1. 드라이버 초기화 때 아래 함수를 정의한다. 실측 작업판 높이 `surface_z_m`는 `base_link` 기준 m다.
2. 준비 자세에서 첫 유효한 큐브 검출로 `field.reset(...)`을 한 번 호출한다. 한 회차 동안 새 영상이 없는 제어 주기에는 `detection=None`을 전달한다.
3. 매 50 ms마다 관절각 6개(rad), 순기구학으로 측정한 그리퍼 중심 XYZ(m), 그리퍼 열림 비율(0~1), 서보 부하로 추정한 파지 여부를 읽는다. 관절 순서는 `config/observation.json`의 `joint_order`와 같다. 이전 행동은 첫 주기에 0벡터, 이후에는 직전 제어기에 실제로 적용한 정규화 명령이다.

```python
import math
import os
import numpy as np
from pick_place.field_policy import FieldPolicy
from pick_place.planar_calibration import PlanarCalibration
from pick_place.perception import CubeDetection

def from_pose_message(msg):
    if msg.header.frame_id != "base_link":
        raise ValueError("base_link 좌표가 필요합니다")
    t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
    p, q = msg.pose.position, msg.pose.orientation
    yaw = math.atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z))
    return CubeDetection(t, np.array([p.x, p.y]), yaw)

def begin_trial(surface_z_m, first_pose_message):
    path = os.environ.get("ROBOTLAB_BOARD_CALIBRATION")
    correction = PlanarCalibration.load(path) if path else None
    field = FieldPolicy("policies/policy_z12_router90.zip", surface_z_m=surface_z_m,
                        planar_calibration=correction)
    field.reset(from_pose_message(first_pose_message))
    return field

def next_action(field, now_s, new_pose, joints, grasp_xyz, opening, held, applied):
    return field.infer(
        time_s=now_s, detection=from_pose_message(new_pose) if new_pose is not None else None,
        joint_rad=joints, grasp_point_m=grasp_xyz, opening=opening,
        held=held, previous_action=applied,
    )
```

`next_action`은 네 개의 수를 반환한다. 앞 세 값은 손끝 XYZ의 한 주기 이동 한도(8, 8, 6 mm)에 대한 비율이고 네 번째 값이 양수이면 그리퍼를 닫는다. 팔 드라이버에서 관절 영점·방향과 서보 부하의 기준을 확인하고, 모터를 끈 상태에서 입력과 출력부터 기록한다. 모터 구동·비상 정지·통신 끊김 처리는 현장 드라이버가 담당한다.

이전 0 mm 배포 정책 영상 경로는 `Doc/02_RobotLab_SAC_Release/validation_1800/recording/simulation.mp4`이다.
