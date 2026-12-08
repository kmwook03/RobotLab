# 05 RobotLab SAC Release · 실습용 배포 모델

기본 파일은 `policies/policy_best.zip`이다. 01번에서 출발해 100만 환경 스텝을 학습하고 놓을 때의 손끝 이동과 그리퍼 동작을 개선했다. 동봉 런타임의 기본 시드 평가에서 10/10, 독립 복합 시뮬레이션에서 47,266/52,160(90.62%)을 기록했다. 고정 복합 시험 320회 모두 작업판 접촉이 관측됐다. 실물 성공률과 접촉력은 아직 측정하지 않았다.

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
video=$(mktemp -d "$PWD/outputs/video_XXXXXXXX")
"$py" -Es -m pick_place.record_video --policy policies/policy_best.zip --seeds 0-9 --output "$video/simulation.mp4"  # 10회 영상 녹화
```

시뮬레이션 영상 경로는 실행 후 출력된다. 현장에 가져갈 때 이 모델 폴더 전체를 복사한다.

평가 중 탑뷰와 사선뷰를 보려면 위의 `python -m pick_place.evaluate` 평가 명령(또는 동봉 Python의 같은 모듈 명령)에 `--preview`를 추가한다. 영상 파일은 녹화 명령으로 저장한다.

## 현장 실습 · 구도와 촬영 순서

모터를 끄고 25 mm 큐브와 작업판을 준비한다. 상단 카메라를 작업판에 가깝게 수직으로 고정하고, 시작 영역 네 모서리와 목표 사각형 전체가 한 화면에 들어오게 한다. 실제 실습의 조명·해상도·초점·크롭을 사용한다. 첫 사진을 확대해 큐브 윗면 네 모서리가 선명한지 확인한다. 손과 그리퍼가 가리거나 반사로 모서리가 사라지면 먼저 구도를 조정한다. 카메라를 옮기거나 해상도를 바꾸면 보정을 다시 확인한다.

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


### 실물에서 같은 관측 이력으로 정책 호출하기

아래 코드를 드라이버 초기화 시 한 번 실행한다. 시뮬레이션과 같은 순서로 정규화한 26개 센서값을 매 제어 주기에 전달한다. 이력형 정책에서는 어댑터가 이전 관측과 학습한 상태 특징을 추가한다.

```python
from stable_baselines3 import SAC
from pick_place.sensor_history import HistoryActor

model = SAC.load("policies/policy_best.zip", device="cpu")
history = HistoryActor(model) if model.observation_space.shape != (26,) else None

def begin_trial():
    if history is not None:
        history.reset()

def infer_action(observation):
    if history is not None:
        return history(observation)
    return model.predict(observation, deterministic=True)[0]
```

준비 자세에서 회차 시작 시 `begin_trial()`을 한 번 호출하고, 제어 주기마다 `infer_action(observation)`을 한 번 호출한다. 출력의 앞 세 값은 제어기의 축별 이동 한도에 대한 비율이고 네 번째 값이 양수이면 그리퍼를 닫는다. 카메라 추정기와 관절 영점·좌표계는 학습 설정과 일치해야 한다. 이 예시는 센서값부터 동작 명령까지의 추론 부분이다.

배포 정책 영상 경로는 `Doc/05_RobotLab_SAC_Release/recording/simulation.mp4`이다.
