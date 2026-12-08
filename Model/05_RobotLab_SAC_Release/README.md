# 05 RobotLab SAC Release · 실습용 배포 모델

기본 파일은 `policies/policy_best.zip`이다. 01번에서 출발해 100만 환경 스텝을 학습하고 지난 배포 정책에 카메라 촬영 시각 보정과 센서 기반 착지 오차 학습을 추가했다. 동봉 런타임의 기본 시드 평가에서 10/10, 고정 복합 시험에서 312/320, 독립 복합 시뮬레이션에서 6,192/6,400 (96.75%)을 기록했다. 고정 복합 시험 320회 모두 작업판 접촉이 관측됐다. 실물 성공률과 접촉력은 아직 측정하지 않았다.

이 폴더 전체를 x86-64 Ubuntu 또는 Windows의 Ubuntu WSL에 복사한다. USB로 옮길 때도 runtime과 models를 포함한다. CPU용 Python 3.11과 추론 라이브러리가 들어 있다.

모델 폴더를 쓰기 가능한 위치에 복사하고 아래 명령을 Ubuntu 터미널에서 한 줄씩 실행한다. 영상 녹화에는 EGL/OpenGL 환경이 필요하다.

WSLg에서 녹화를 시작하면 `RobotLab recording` 창에 저장 중인 프레임이 표시된다. 창에서 `q` 또는 `Esc`를 누르면 창만 닫히고 녹화는 계속된다. 창 없이 녹화하려면 녹화 명령 끝에 `--no-preview`를 추가한다.

기본 녹화 화면은 04번과 같은 왼쪽 탑뷰·오른쪽 사선뷰다. 기존 단일 화면은 녹화 명령에 `--camera demo_view`를 추가해 선택한다.


## WSL에서 명령을 직접 실행하기

탐색기에서 이 모델 폴더를 선택하고 Ctrl+Shift+C로 경로를 복사한다. Ubuntu에서 첫 줄을 실행한 뒤 경로를 붙여넣는다.

```bash
IFS= read -r -p '복사한 Windows 모델 폴더 경로: ' model_win
cd -- "$(wslpath -u "${model_win//\"/}")"
```

첫 사용 시 아래 명령으로 동봉 런타임을 WSL 홈의 새 디렉터리에 푼다. 각 줄이 성공하면 다음 줄을 실행한다. 같은 터미널에서는 이후 평가·녹화 명령만 반복하면 된다.

```bash
runtime_dir=$(mktemp -d "$HOME/robotlab-runtime-XXXXXXXX")
cat runtime/linux-x86_64.part* > "$runtime_dir/bundle.tgz"
printf '%s  %s\n' "$(cat runtime/sha256)" "$runtime_dir/bundle.tgz" | sha256sum -c -  # OK가 나온 뒤 다음 줄 실행
tar -xzf "$runtime_dir/bundle.tgz" -C "$runtime_dir"
py="$runtime_dir/bin/python3.11"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl
mkdir -p outputs
out=$(mktemp -d "$PWD/outputs/evaluation_XXXXXXXX")
"$py" -Es -m pick_place.evaluate --policy policies/policy_best.zip --output-dir "$out"  # 시드 0~9 평가와 결과 저장
"$py" -Es -m pick_place.check_field_replay --policy policies/policy_best.zip  # 현장 추론 함수와 시뮬레이터의 4차원 행동을 시드 0~9에서 대조
video=$(mktemp -d "$PWD/outputs/video_XXXXXXXX")
"$py" -Es -m pick_place.record_video --policy policies/policy_best.zip --seeds 0-9 --output "$video/simulation.mp4"  # 10회 영상 녹화
```

시뮬레이션 영상 경로는 실행 후 출력된다. 현장에 가져갈 때 이 모델 폴더 전체를 복사한다.

평가 중 탑뷰와 사선뷰를 보려면 위의 `python -m pick_place.evaluate` 평가 명령(또는 동봉 Python의 같은 모듈 명령)에 `--preview`를 추가한다. 영상 파일은 녹화 명령으로 저장한다.

## 현장 실습 · 구도와 촬영 순서

모터를 끄고 25 mm 큐브와 작업판을 준비한다. 상단 카메라를 작업판에 가깝게 수직으로 고정하고, 시작 영역 네 모서리와 목표 사각형 전체가 한 화면에 들어오게 한다. 실제 실습의 조명·해상도·초점·크롭을 사용한다. 첫 사진을 확대해 큐브 윗면 네 모서리가 선명한지 확인한다. 손과 그리퍼가 가리거나 반사로 모서리가 사라지면 먼저 구도를 조정한다. 카메라를 옮기거나 해상도를 바꾸면 보정을 다시 확인한다.

시뮬레이션에서 같은 320개 배치에 6 mm 평행 이동과 1.5° 회전 보정 오차를 추가했을 때 이 모델의 성공은 312회에서 240회로 줄었다. 실제 카메라도 목표 근처와 시작 영역 양 끝의 오차를 각각 기록한다.

다음은 위치 오차를 확인하기 위한 권장 배치다. 좌표는 `base_link` 기준 m이며 큐브 **중심**을 표시 위에 놓는다. 실제로 측정한 중심을 기준값으로 기록한다.

| 촬영 순서 | 배치 | 사진과 인식 결과에서 확인할 점 |
|---|---|---|
| 기준점 | 빨간 표시점 (0.270, 0.000)에 배정 색 큐브 한 개 | 기준 XY와 검출 XY의 차이를 mm로 기록한다. |
| 시작 영역 끝 | X 0.270·0.330과 Y −0.060·+0.060의 네 조합에 한 장씩 | 화면 가장자리에서 윗면이 잘리거나 한 축 오차가 커지는지 본다. |
| 목표와 회전 | 목표 중심 (0.390, 0.000)에서 한 장, 중심을 유지하고 약 30° 돌려 한 장 | 중심 추정은 유지되고 yaw가 회전에 따라 변하는지 본다. 정사각형의 yaw는 90° 주기로 비교한다. |
| 색상·가림 | 사용할 빨강·파랑·녹색을 같은 위치에서 한 개씩 교체한다. 손을 뺀 정상 사진과 그리퍼가 일부 가리는 사진을 따로 찍는다. | 색별 검출 누락과 불확실한 관측을 기록한다. 첫 기준점에서 좌표까지 확인한 뒤 나머지를 찍는다. |

### 보정점과 검증 사진은 얼마나 준비하나?

1. 카메라를 고정하고 `yolo/cube_vision/config/vision.yaml`의 `calibration.points_m`을 실제 작업판의 좌표로 맞춘다. 보정 도구는 최소 4개 위치가 필요하고, 시작 영역과 목표 주변에 분산된 6개 이상을 권장한다. 기본 설정에는 8개 위치가 있다.
2. 아래 보정 명령을 실행하면 **설정한 각 위치마다** 큐브 중심을 놓고 Space로 정지한 뒤 윗면 모서리 4개를 클릭한다. 여기서는 큐브 윗면 높이에서 픽셀과 로봇 XY의 대응을 구한다. 빈 작업판 사진에 점을 찍는 03·04번 절차와 보정 대상이 다르다.
3. 보정 후에는 기준점·시작 영역 모서리·목표 중심·목표 회전으로 구성한 **7개 배치**에서 좌표와 방향을 확인하길 권장한다. 보정에 쓰지 않은 위치도 추가해 오차를 확인한다. 실측 X·Y와 검출 X·Y를 같은 단위로 맞추고 각 축의 차이를 mm로 기록한다.
4. 위 수량은 좌표 검증을 위한 권장 배치다. YOLO를 새로 학습한다면 조명·색·가림·배경이 다른 촬영 세션을 추가하고 세션 단위로 학습과 검증을 나눈다. 이미 현장 검출 가중치가 준비돼 있으면 아래 2번 보정 단계부터 진행한다.

### 카메라 촬영·보정과 ROS 확인

이 폴더의 SAC 가중치는 로봇 동작 정책이다. 현장 인식기로 저장소의 YOLO Pose를 쓸 경우 카메라 PC에 `yolo/` 폴더와 ROS 2·카메라 환경을 별도로 준비한다. 다음 명령은 **카메라 PC의 `yolo/` 디렉터리**에서 실행한다. 해당 설치에 맞는 큐브 검출 가중치·메타데이터와 보정값이 이미 있으면 좌표 확인부터 진행한다.

1. **학습 사진이 필요할 때** 촬영 도구가 카메라를 직접 열도록 한다. 장치를 점유한 카메라 발행기는 촬영하는 동안 종료한다. 화면을 Space로 고정한 뒤 큐브 박스와 윗면 꼭짓점 4개, tip 박스와 점을 표시하고 저장한다. 가려진 점은 N으로 처리한다. 정상 배치 외에 빈 작업판과 가림 장면도 넣고, 세션을 달리해 검증용 사진을 확보한다.

```bash
python3 yolo_dataset_tool.py  # 카메라 촬영·라벨링 도구 실행
python3 yolo_finetune.py --name cube_pose  # 현장 사진으로 큐브 인식 가중치 생성
```

2. **카메라 보정과 위치 검사.** `cube_vision/config/vision.yaml`의 보정점 좌표를 작업판의 실측값으로 설정한다. 각 표시 위에 큐브 중심을 놓고 윗면 네 모서리를 클릭한다. 보정점 외의 위치에서도 표시 좌표와 측정 XY를 비교하고, 추정한 한 변이 약 25 mm인지 본다.

```bash
python3 cube_calibrate.py  # 큐브 윗면 높이에서 픽셀을 로봇 XY로 변환하는 보정값 저장
python3 yolo_pose_live.py  # 현장 검출 가중치로 꼭짓점·XY·yaw 확인
```

3. **ROS 관측 확인.** 수업 ROS 환경에서 빌드된 `cube_vision` 패키지와 현장 가중치·보정값을 준비한 뒤 라이브 확인 창을 닫고 발행기를 실행한다. 두 번째 명령은 같은 ROS 환경의 다른 터미널에서 실행한다.

```bash
ros2 launch cube_vision cube_vision.launch.py python_executable:="$(command -v python3)"  # 상단 카메라와 검출 노드 시작
ros2 topic echo /vision/cube/pose --once  # base_link의 큐브 자세 메시지 한 개 확인
```

**실물 구동 준비.** 검출 XY·yaw·촬영 시각, 실제 관절과 그리퍼 피드백으로 정책의 26차원 관측을 구성하고, 4차원 출력(XYZ 이동·그리퍼)을 장비 드라이버에 연결해야 한다. 이 패키지에는 장비별 구동기가 포함되어 있지 않다. 먼저 모터를 끈 상태로 입력 단위·축 방향·목표 명령을 확인한다. 담당자가 정지 기능과 가동 범위를 검증한 뒤 큐브 없이 저속 경로 확인 → 고정 큐브 → 무작위 배치 순으로 진행한다.

**실습 판정 기록** · 목표 중심 (0.390, 0.000) m, 한 변 50 mm. 회차별로 시작 XY·yaw, 집기·들기·운반·완전 해제 여부, 목표 안 연속 유지 시간과 종료 사유를 적는다. 성공 조건은 30초 이내에 큐브 밑면 전체가 목표 안에서 연속 2초 유지되는 것이다. 공식 실물 검사는 동일 설정으로 4회 진행한다.


### 작업판 표시점으로 남은 XY·yaw 보정 오차 줄이기

기본 카메라 보정을 마친 후 작업판 여러 위치에서 비슷한 방향의 평행 이동·회전 오차가 남을 때 쓰는 선택 단계다. 렌즈 왜곡, 잘못된 축 방향이나 크게 틀어진 원근 보정은 먼저 카메라 보정 단계에서 확인한다.

1. 시작 영역과 목표 쪽을 포함해 넓게 분포한 표시점 여섯 곳의 실제 중심 XY(m)를 측정한다. 모터를 끈 상태에서 각 표시점의 카메라 검출 중심을 읽는다. 큐브 검출기를 사용한다면 큐브 중심을 표시점에 맞춰 놓고 같은 색상·조명에서 반복 측정한 평균 XY를 쓴다.
2. 모델 폴더에서 `nano board_landmarks.csv`로 파일을 만들고 첫 줄을 아래와 같이 입력한다. 이후 한 줄에 표시점 한 곳을 기록한다. `seen`은 기존 보정 이후 ROS가 보고한 좌표, `base`는 작업판에서 독립적으로 실측한 좌표다. 네 곳은 `fit`, 별도 두 곳은 `check`로 표시한다. 기준점들이 한 줄에 몰리지 않게 한다.

```text
split,seen_x_m,seen_y_m,base_x_m,base_y_m
```

3. WSL 런타임을 준비한 터미널에서 다음 명령을 실행한다. `check_before_rmse_mm`와 `check_after_rmse_mm`, 최대 오차를 비교해 별도로 둔 점에서도 오차가 줄었는지 확인한다. 회전·이동 보정으로 개선되지 않으면 표시점 대응과 기본 카메라 보정을 재확인한다.

```bash
cal_dir=$(mktemp -d "$PWD/outputs/board_calibration_XXXXXXXX")
"$py" -Es -m pick_place.planar_calibration --landmarks board_landmarks.csv --out "$cal_dir/correction.json"  # 작업판 표시점으로 평면 회전·이동 추정 및 검사용 점의 오차 출력
"$py" -Es -m pick_place.check_field_replay --policy policies/policy_best.zip --calibrated-inputs  # 시뮬레이터에서 보정값을 거친 실습용 입력과 기준 행동 비교
```

표시점 관측에 축별 표준편차 1 mm인 잡음을 넣은 시뮬레이션에서는 같은 보정 오차 배치에서 네 점을 사용한 후 310/320이 성공했다. 보정 전은 240/320이었다. 실제 장비에서는 검사용 점에서 직접 측정한 오차를 기준으로 판단한다.

4. 검사용 표시점에서 오차 감소를 확인한 뒤, 실습 드라이버를 시작할 터미널에서 아래 한 줄을 실행한다. 다음 절의 예제가 해당 파일을 읽는다. ROS 발행기에서 이미 같은 보정을 적용한다면 환경 변수를 비워 두어 변환이 한 번만 적용되게 한다. 카메라나 작업판을 옮겼다면 표시점을 다시 측정한다.

```bash
export ROBOTLAB_BOARD_CALIBRATION="$cal_dir/correction.json"  # 이번 설치에서 확인한 보정 파일 선택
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
    field = FieldPolicy("policies/policy_best.zip", surface_z_m=surface_z_m,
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

`next_action`은 네 개의 수를 반환한다. 앞 세 값은 손끝 XYZ의 한 주기 이동 한도(8, 8, 6 mm)에 대한 비율이고 네 번째 값이 양수이면 그리퍼를 닫는다. 실습 드라이버에서 관절 영점·방향과 서보 부하의 기준을 확인하고, 모터를 끈 상태에서 입력과 출력부터 기록한다. 모터 구동·비상 정지·통신 끊김 처리는 현장 드라이버가 담당한다.

배포 정책 영상 경로는 `Doc/05_RobotLab_SAC_Release/validation_1800/recording/simulation.mp4`이다.
