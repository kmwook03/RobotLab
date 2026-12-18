# RobotLab · SO-101 단일 큐브 Pick-and-place

> **최종 모델 (2026-12-18): 01v3 · `v3_ft`** — 정책 `Model/01v3_RobotLab_PPO/policies/v3_ft_policy_final.zip`, 코드 `Simulation/01v3_RobotLab_PPO/`, 현장 실행 `./field_run.sh`. 아래 01~05 안내의 폴더는 `Unused/`로 옮겼다.

참가자 · 김민욱, 정지인, 황진섭

무작위 위치와 방향으로 놓인 25 mm 큐브를 SO-101 로봇팔로 집어 50 mm 정사각형 안에 내려놓는다. MuJoCo에서 SAC(stable-baselines3)로 팔의 행동을 학습한다. 실물에서는 상단 카메라의 YOLO 검출을 로봇 기준 좌표로 변환하고, 학습된 정책이 손끝 이동과 그리퍼 개폐를 결정한다. 실물 한 회차를 진행할 때는 [ONESHOT 실행 순서](ONESHOT.md)를 사용한다.

## Jetson에서 바로 시작하기

실물 실행은 **[ONESHOT 0~8절](ONESHOT.md)**을 따른다. Jetson 홈에는 기본 ROS 설치(`~/ros2_base` 또는 `~/ros_base`)와 `~/RobotLab`을 둔다. 드라이버, 비전, 배포 가중치가 저장소에 들어 있다. Jetson에서 실행할 경우 PC에 ROS를 따로 설치할 필요가 없다. Python 패키지와 Jetson용 CUDA·카메라 라이브러리는 [최초 설치](ONESHOT.md)에서 확인한다.

설치 후 Jetson의 새 Bash에서 다음 블록으로 환경만 확인할 수 있다.

```bash
source ~/RobotLab/field_setup.bash check &&
pwd && command -v python &&
ros2 pkg prefix so101_driver && ros2 pkg prefix cube_vision
```

[환경 설정 파일](field_setup.bash)의 인수는 터미널마다 다르다. 카메라는 `vision`, 드라이버는 `01`, 상태 확인은 `check`, 정책은 `01`부터 `05`까지다. 카메라와 팔을 켜는 명령은 ONESHOT 4~8절에 있다.

## 처음 사용하는 순서

| 원하는 결과 | 따라갈 순서 | 끝나면 확인할 것 |
|---|---|---|
| PC에서 로봇이 움직이는 영상 보기 | 아래 **WSL에서 저장소 받기 → 배포 정책 평가 환경 → 평가와 영상** | 시드 10개의 회차별 CSV와 MP4 |
| 모델을 직접 학습하기 | WSL에 복제한 뒤 [01 교사·학생](Simulation/01_RobotLab_SAC_Curriculum/README.md) 또는 [02 놓기 학습](Simulation/02_RobotLab_SAC_Release/README.md) | 이번 실행에서 저장된 정책 ZIP과 그 파일로 평가한 성공 횟수 |
| 실물 팔로 큐브 옮기기 | [ONESHOT](ONESHOT.md) **0절**에서 PC–Jetson 연결을 확인하고 1~8절 진행 | 선택한 정책의 관절 목표를 먼저 확인한 뒤 실물 한 회차 수행 |
| 모델과 비전의 구현 이해하기 | [01 구현](Simulation/01_RobotLab_SAC_Curriculum/구현_가이드.md) · [02 구현](Simulation/02_RobotLab_SAC_Release/구현_가이드.md) · [YOLO 구현](yolo/구현_가이드.md) | 관측·행동·좌표 변환과 검증 방법을 코드에서 확인 |

**모델을 고를 때** · MuJoCo는 팔과 큐브의 움직임·접촉을 계산하는 시뮬레이터다. 01~05는 같은 작업을 수행하는 팔 제어 정책이다. 실물에서는 공통 YOLO 모델 한 개가 큐브를 검출하고, 카메라 보정 코드가 계산한 좌표를 선택한 팔 정책에 전달한다. 기존 정책으로 시뮬레이션 영상을 볼 때는 카메라 촬영과 YOLO 학습을 건너뛸 수 있다.

## 디렉터리

```text
RobotLab/
├── Simulation/     WSL 학습 환경, MuJoCo 장면, 보상, 학습·평가·녹화 코드
├── Model/          학습이 끝난 정책, 실행 코드, 로봇 파라미터
├── Doc/            정책별 평가 CSV·영상, 실험 조건, 현장 진단
├── yolo/           사진 수집·라벨링, YOLO 학습, 카메라 보정, ROS 자세 발행
├── driver/         SO-101 서보 드라이버 ROS 패키지 so101_driver
├── field_setup.bash  Jetson Bash 환경과 작업 위치 선택
└── ONESHOT.md      설치 확인부터 관절 미리보기와 실물 한 회차까지
```

`Simulation/`, `Model/`, `Doc/`에서 같은 번호가 같은 모델을 가리킨다.

| 번호 | 학습과 실행 | 안내 |
|---|---|---|
| 01 · SAC Curriculum | 큐브의 실제 상태를 보는 교사를 학습하고, 카메라·서보 관측을 쓰는 학생에게 증류한 뒤 비대칭 SAC로 개선한다. 실물에는 학생 정책을 사용한다. | [학습](Simulation/01_RobotLab_SAC_Curriculum/README.md) · [배포](Model/01_RobotLab_SAC_Curriculum/README.md) |
| 02 · SAC Release | 시연으로 초기화한 SAC를 학습하고 운반·놓기 동작을 개선한다. 최종 12 mm 버전은 회차 첫 관측으로 정책을 고르고 선택된 정책이 매 주기 행동을 출력한다. | [학습](Simulation/02_RobotLab_SAC_Release/README.md) · [배포](Model/02_RobotLab_SAC_Release/README.md) |
| 03 · G25-645 | 종합 완주와 무재시도 성공 | [추가 학습](Simulation/03_RobotLab_G25_645/README.md) · [배포](Model/03_RobotLab_G25_645/README.md) · [결과](Doc/03_RobotLab_G25_645/README.md) |
| 04 · G25-1448 | 수평 운반과 하강 경로 | [추가 학습](Simulation/04_RobotLab_G25_1448/README.md) · [배포](Model/04_RobotLab_G25_1448/README.md) · [결과](Doc/04_RobotLab_G25_1448/README.md) |
| 05 · G24-2129 | 첫 파지 자세와 정밀 착지 | [추가 학습](Simulation/05_RobotLab_G24_2129/README.md) · [배포](Model/05_RobotLab_G24_2129/README.md) · [결과](Doc/05_RobotLab_G24_2129/README.md) |

03~05는 기존 정책의 계수를 진화 전략으로 조정한 실험 후보이며, 실물 검증 전이다. [동일 조건 736회 비교](Doc/README.md)에서 결과를 확인한다.

## WSL에서 저장소 받기

**03~05를 실행하려면** 세 폴더가 들어 있는 작업 사본을 사용한다. 원격에 반영되기 전에는 아래 clone으로 새 모델을 받을 수 없다. 이미 이 사본이 있으면 clone 단계를 건너뛴다.

이 절부터는 **PC 시뮬레이션 전용**이다. Jetson의 ROS 환경과 분리한다. Ubuntu WSL의 Bash에서 처음 한 번 실행한다. 01·02 모델과 현장 실행 안내가 함께 있는 `kmwook03/RobotLab`의 `main` 브랜치를 사용한다.

```bash
mkdir -p "$HOME/src"
cd "$HOME/src"
git clone --depth 1 --single-branch --branch main https://github.com/kmwook03/RobotLab.git RobotLab
```

이미 이 브랜치를 복제했다면 다음 블록부터 시작한다.

```bash
cd "$HOME/src/RobotLab"
git branch --show-current  # main 확인
ls Model Simulation ONESHOT.md  # 배포 모델·학습 소스·현장 안내 확인
```

## 설치 · 배포 정책 평가 환경

WSL에서 `01`부터 `05` 중 하나를 선택한다. 평가는 매번 새 폴더에서 실행한다. 02는 저장소에 보관된 원본 설정을 유지하면서 평가용 사본에 12 mm 설정과 정책을 함께 적용한다.

```bash
(
set -e
repo="$HOME/src/RobotLab"
IFS= read -r -p '평가할 모델 번호 (01~05): ' model
mkdir -p "$repo/outputs"
work=$(mktemp -d "$repo/outputs/eval_XXXXXXXX") || exit 1
unset policy
case "$model" in
  01) cp -a "$repo/Model/01_RobotLab_SAC_Curriculum/." "$work/" && policy=policies/asym_s13_v4l_policy_best.zip ;;
  02) cp -a "$repo/Model/02_RobotLab_SAC_Release/." "$work/" && cp -a "$work/candidates/z12/"{config,models,policies} "$work/" && policy=policies/policy_z12_router90.zip ;;
  03) cp -a "$repo/Model/03_RobotLab_G25_645/." "$work/" && policy=policies/policy_best.zip ;;
  04) cp -a "$repo/Model/04_RobotLab_G25_1448/." "$work/" && policy=policies/policy_best.zip ;;
  05) cp -a "$repo/Model/05_RobotLab_G24_2129/." "$work/" && policy=policies/policy_best.zip ;;
  *) echo '모델 번호는 01~05입니다. 이 블록을 다시 실행하세요.' ;;
esac
test -f "$work/${policy:-}" && printf '%s\n' "$work" > "$repo/outputs/last_eval.txt" && echo "$work"
)
```

경로가 출력되면 Python 3.11 환경을 준비한다. Ubuntu가 venv 패키지를 요구하면 `sudo apt install python3-venv` 후 블록을 다시 실행한다.

```bash
(
set -e
work=$(cat "$HOME/src/RobotLab/outputs/last_eval.txt")
cd "$work"
python3 -m venv .bootstrap
.bootstrap/bin/python -m pip install uv
.bootstrap/bin/uv python install 3.11
.bootstrap/bin/uv venv --python 3.11 --seed .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-robot.txt opencv-python==4.11.0.86  # 팔 정책 실행 환경과 MP4 녹화 모듈 설치
)
```

설치 블록은 별도 셸에서 끝난다. 다음 블록은 `outputs/last_eval.txt`에서 마지막으로 준비한 작업 폴더를 읽고 그 안의 가상환경을 다시 활성화한다. 다른 평가를 준비하면 이 경로가 바뀐다.

## 실행 · 평가와 영상

```bash
work=$(cat "$HOME/src/RobotLab/outputs/last_eval.txt") &&
cd "$work" && source .venv/bin/activate &&
{
  policy=policies/asym_s13_v4l_policy_best.zip
  if [[ -f policies/policy_best.zip && ! -f policies/asym_s13_v4l_policy_best.zip ]]; then policy=policies/policy_best.zip; fi
  if [[ -f policies/policy_z12_router90.zip ]]; then policy=policies/policy_z12_router90.zip; fi
  echo "$work / $policy"
  OMP_NUM_THREADS=1 python -m pick_place.evaluate --policy "$policy" --seeds 0-9 --output-dir outputs/check  # 기본 배치 10회의 성공과 종료 사유 기록
  cat outputs/check/evaluation_summary.json  # 성공 횟수와 전체 회차 확인
  MUJOCO_GL=egl python -m pick_place.record_video --policy "$policy" --seeds 0-9 --no-preview --output outputs/video/simulation.mp4  # 창 없이 10회 녹화
  realpath outputs/check/evaluation_episodes.csv outputs/video/simulation.mp4  # 생성된 파일의 WSL 절대 경로 표시
}
```

회차별 기록은 `outputs/check/evaluation_episodes.csv`, 영상은 `outputs/video/simulation.mp4`다. WSLg에서 평가를 실시간으로 보려면 평가 명령 끝에 `--preview`를 붙인다. 새 정책을 학습할 때는 모델별 Simulation 안내의 설치 단계부터 진행한다. 03~05는 Simulation의 공통 탐색 코드를 사용한다.

### 실패 회차를 영상과 대조하기

같은 작업 폴더에서 `outputs/check/evaluation_episodes.csv`의 시드와 영상의 시드를 맞춘다. `termination_reason`은 회차가 끝난 직접 사유이고, `final_goal_status`와 `final_goal_overrun_mm`는 종료 순간 큐브 밑면이 목표 경계를 벗어났는지와 그 거리를 보여준다. 예를 들어 `timeout`과 양수 초과 거리가 함께 있으면 제한 시간에 목표 밖에서 끝난 회차다. 목표 안에서 시간 초과한 회차는 들기·운반·해제·정지와 2초 유지 조건을 차례로 확인한다.

## 제어와 성공 판정

| 항목 | 현재 구현 |
|---|---|
| 시작 | 빈 그리퍼로 시작한다. 로봇 기준 큐브 중심 X 0.270~0.330 m, Y −0.060~+0.060 m, yaw −π~+π에서 시드별 배치를 생성한다. |
| 제어 | 20 Hz로 정책을 호출한다. 손끝 XYZ 이동 한도는 한 주기에 각각 8, 8, 6 mm다. IK가 손끝 목표를 관절 목표로 변환한다. |
| 01 행동 | 손끝 XYZ 이동, 손목 회전, 그리퍼 개폐의 5개 값. 학생은 최근 4주기의 관측을 사용한다. |
| 02~05 행동 | 손끝 XYZ 이동과 그리퍼 개폐의 4개 값. 제어기가 큐브 방향에 손목을 맞춘다. 12 mm는 손끝 목표 Z의 하한이다. |
| 목표 | 중심 (0.390, 0.000) m, 한 변 50 mm. 큐브 밑면 꼭짓점 네 개가 모두 안에 있어야 한다. |

시뮬레이션 판정기는 양쪽 턱의 접촉, 밑면이 작업면에서 5 mm 이상 들린 상태, 목표까지 운반한 이력을 확인한다. 01은 운반 인정에 목표 위에서 밑면 15 mm 이상을 요구하고, 운반 전에 로봇이 닿은 채 15 mm 아래에서 큐브가 30 mm 넘게 움직이면 끌기(`cube_dragged`)로 실패 처리한다. 이후 그리퍼가 완전히 열려 접촉이 풀리고 큐브가 목표 안 작업면에 안정적으로 놓인 상태가 **2초 연속** 유지되어야 한다. 이 시간까지 포함한 회차 제한이 **30초(600스텝)**다. 영상에서 실패 원인을 확인할 때는 같은 시드의 CSV를 함께 본다. 목표 경계에 걸친 상태에서 기다리면 시간 초과로 끝날 수 있다.

## 실물 로봇 연결

1. 저장소의 배포 모델로 검출과 보정을 먼저 확인한다. 재학습이 필요할 때만 현장 사진을 수집하고 라벨링한다. 초기 객체 검출은 YOLO가 담당하고 OpenCV는 검출 영역의 윤곽·자세 계산을 보조한다. [사진 수집과 학습](yolo/docs/vision_training.md)
2. 카메라와 작업판을 고정한 뒤 기준점 8곳에서 보정한다. 별도 실측점에서 ROS가 발행하는 `base_link` 좌표의 XY와 yaw를 확인한다.
3. 카메라 자세와 실제 관절·그리퍼 부하가 함께 들어오는지 확인하고, 선택한 정책의 관절 목표를 무구동으로 미리 본다. 축 방향·영점과 정지 기능을 확인한 뒤 실물 한 회차를 시작한다. [장치별 명령](ONESHOT.md)

## 검증 기록

| 배포 정책 | 기본 시드 0~9 | 고정 복합 시험 320회 |
|---|---:|---:|
| 01 · 학생 `asym_s13_v4l` (끌기 판정) | 10/10 (100%) | 202/320 (63.12%) |
| 02 · 12 mm | 10/10 (100%) | 299/320 (93.44%) |

복합 시험은 카메라 좌표 오차, 큐브 질량, 접촉 마찰을 함께 바꾼다. 고정 시드는 1700000부터 1700319까지다. 02의 기본 10개 시드는 후보 선별에도 사용했다. 02는 별도 시드 320회에서 302회(94.38%) 성공했다. 01은 2026-12-11에 학생을 바꾸면서 판정에 끌기 실패를 더했다(아래 판정 설명). 01 복합 시험 실패 118회 중 74회가 끌기 판정이다. 이전 01 학생 `asym_s13_v1`은 이전 판정으로 6/10, 224/320이었지만 큐브를 작업면에 끌어 옮겼다. 표는 시뮬레이션 기록이며 실물 성능은 현장에서 별도로 측정한다. [동일 조건 비교](Doc/benchmark_01_02/README.md) · [02 독립 시험 기록](Doc/02_RobotLab_SAC_Release/z12_router90/README.md)
