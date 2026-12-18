# 02 · RobotLab SAC Release · 학습

[구현 가이드 · 구성 요소와 처리 순서](구현_가이드.md)

실물에서 배포 정책부터 실행할 때는 [배포 모델](../../Model/02_RobotLab_SAC_Release/README.md)을 사용한다. 아래 절차는 학습과 평가를 다시 수행할 때 사용한다. 2~3절은 원래 0 mm SAC 정책을 재구성한다. 12 mm 후속 학습은 저장소 루트에서 [첫 적응 학습](../../Doc/02_RobotLab_SAC_Release/z12_candidate/README.md) → [운반 개선](../../Doc/02_RobotLab_SAC_Release/z12_refined/README.md) → [최종 모델 비교](../../Doc/02_RobotLab_SAC_Release/z12_router90/README.md) 순서로 확인한다.

**소요 시간**은 100만 환경 스텝 SAC 단계에서 CPU 실측 54.7분이었다. 시연 전처리, 초기화, 개방 동작 탐색 및 평가는 별도다.

이 모델은 01번을 기반으로 한다. 매 제어 주기에 센서 이력으로 손끝 XYZ 이동량과 그리퍼 개폐를 직접 출력한다. RobotLab의 MuJoCo 로봇 모델과 Gymnasium 환경·관측·보상·평가 구성을 사용한다. 손목은 기존 IK 제어기의 큐브 방향 정렬을 사용한다. 메인 SAC Curriculum은 손목 yaw까지 출력한다.

### 어떤 절부터 실행할까?

- **배포된 12 mm 정책을 바로 평가**하려면 [루트 README](../../README.md)의 평가 환경에서 02를 선택한다.
- **시연부터 온라인 SAC까지 직접 학습**하려면 아래 1절과 2절을 진행한다. 이번 학습의 출력은 `$run/sac/policy_final.zip`이다.
- **기록된 0 mm 놓기 후보를 재현**하려면 1절에서 환경과 변수를 준비한 뒤 3~4절로 진행한다. 3절은 저장소에 동봉한 이전 가중치 `$prior`와 착지 데이터를 읽는다. 따라서 2절의 학습이 끝날 때까지 기다릴 필요가 없다.

## 1. WSL 작업 폴더와 Python 3.11 준비

처음이면 [WSL에서 저장소 받기](../../README.md#wsl에서-저장소-받기)를 먼저 실행한다. WSL에서 학습 소스로 이동하고, 아래 단계에서 비교할 가중치 경로를 지정한다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
initial="$PWD/training_data/initial_sac.zip"
prior="$repo/Model/02_RobotLab_SAC_Release/policies/policy_release_1000.zip"
deployed="$repo/Model/02_RobotLab_SAC_Release/policies/policy_best.zip"
ls -lh "$initial" "$prior" "$deployed"  # 초기화·비교·0 mm 평가용 가중치 세 개 확인
```

Python 3.11이 없으면 시스템 Python으로 설치용 가상환경을 만든 뒤 uv로 3.11을 준비한다. Ubuntu에서 venv 모듈이 빠졌다면 먼저 `sudo apt install python3-venv`를 실행한다.

```bash
(
set -e
cd "$HOME/src/RobotLab/Simulation/02_RobotLab_SAC_Release"
python3 -m venv .bootstrap
.bootstrap/bin/python -m pip install uv
.bootstrap/bin/uv python install 3.11
.bootstrap/bin/uv venv --python 3.11 --seed .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
)
```

## 2. 시연 초기화와 온라인 SAC 학습

`demonstrations/`에는 실제 초기화에 사용한 시연 배치 40개가 있다. 설치 후 각 블록을 새 Bash에서 실행할 수 있다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
initial="$PWD/training_data/initial_sac.zip"
mkdir -p outputs
run=$(mktemp -d "$PWD/outputs/release_XXXXXXXX")
python -m pick_place.fit_sensor_tree --data demonstrations --output "$run/forest.npz" --split-distance --robust-pose  # 관측 이력에서 동작 단계 전환 학습
python -m pick_place.fit_pose_heads --initial "$initial" --memory "$run/forest.npz" --data demonstrations --out "$run/initial"  # 01번 정책에서 손끝·그리퍼 출력 초기화
python -m pick_place.train_history_sac --initial "$run/initial/policy_best.zip" --data demonstrations --out "$run/sac" --guarded --online --seed 804 --device cpu  # 시뮬레이션 환경 전이 100만 개와 SAC 업데이트 30,000회
python -m pick_place.search_release --release-motion --initial "$run/sac/policy_final.zip" --out "$run/release" --rounds 5 --seed 808 --workers 2  # 개방 시점과 손끝 이동을 보상으로 추가 탐색
```

## 3. 착지 오차 학습과 카메라 보정

카메라가 제공한 큐브 위치와 그리퍼 센서 이력으로 착지 오차를 예측한다. 시뮬레이터가 측정한 실제 착지점은 학습할 때 정답으로 쓴다. 실행 중에는 촬영 시각의 그리퍼 위치를 찾아 카메라 검출값을 반영하고, SAC 정책이 매 50 ms마다 손끝 XYZ 이동량과 그리퍼 개폐를 출력한다.

배포 후보 9번을 재구성하려면 1단계의 작업 폴더에서 다음 명령을 실행한다. 동봉한 데이터에는 이전 정책으로 1,024회 시행해 얻은 개방 관측 1,005개가 들어 있다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prior="$repo/Model/02_RobotLab_SAC_Release/policies/policy_release_1000.zip"
mkdir -p outputs
tune=$(mktemp -d "$PWD/outputs/fused_XXXXXXXX") && printf '%s\n' "$tune" > outputs/last_fused.txt
python -m pick_place.train_paced --initial "$prior" --samples training_data/release_landings.npz --candidates training_data/fused_candidates.json --candidate-index 9 --out "$tune/selected"  # 착지 오차 회귀를 다시 학습하고 선택된 행동 가중치 재구성
```

이후 블록은 `outputs/last_fused.txt`에 기록된 마지막 후보 작업 폴더를 사용한다. 데이터 수집과 후보 탐색까지 반복하려면 아래 명령을 사용한다. 검색은 23개 후보와 이전 정책을 같은 시작 자세에서 비교한다. 후보마다 복합 96회로 선별한 뒤, 선별 후보를 새 복합 320회와 기본 64회에서 평가한다. 전체 후보 중 9번 파일의 이름은 `candidate_009.zip`이다. 이번 배포 선정에는 별도의 개발·독립 시험도 사용했다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prior="$repo/Model/02_RobotLab_SAC_Release/policies/policy_release_1000.zip"
tune=$(cat outputs/last_fused.txt) && test -d "$tune" &&
{
python -m pick_place.measure_release --policy "$prior" --start-seed 51000000 --trials 1024 --workers 4 --out "$tune/landings.npz"  # 개방 시점 센서값과 실제 착지 오차 기록
python -m pick_place.train_paced --initial "$prior" --samples "$tune/landings.npz" --candidates training_data/fused_candidates.json --seed 55000000 --workers 4 --out "$tune/search"  # 후보별 성공 횟수와 성공률 비교
}
```

## 4. 평가와 녹화

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
tune=$(cat outputs/last_fused.txt) && test -d "$tune" &&
{
python -m pick_place.assess_million --policy "$tune/selected/policy_best.zip" --out "$tune/test" --workers 2  # 이번 학습 결과로 기본 10회와 복합 320회 평가
python -m pick_place.record_video --policy "$tune/selected/policy_best.zip" --seeds 0-9 --output "$tune/video/simulation.mp4"  # 시드 10회의 전체 동작 녹화
}
```

이전 0 mm 정책의 시드 0~9 영상 경로는 `Doc/02_RobotLab_SAC_Release/validation_1800/recording/simulation.mp4`다.

## 추가 실험 · 카메라 오차·큐브 질량·접촉 마찰 복합 시험

한 회차에 세 조건을 함께 바꾼다. 위치와 각도에 오차가 섞인 관측을 정책에 주고, 성공 여부는 시뮬레이터의 실제 큐브와 그리퍼 상태로 판정한다. 이 절의 0 mm 정책은 고정 복합에서 312/320, 후보 선정 후 별도 시드에서 6,192/6,400 (96.75%)을 기록했다. 아래 명령은 매 회차 누적 성공/시도 횟수를 출력한다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
deployed="$repo/Model/02_RobotLab_SAC_Release/policies/policy_best.zip"
python -m pick_place.benchmark --policy "$deployed" --start-seed 1700000 --trials 320  # 기본 복합 벤치마크
python -m pick_place.benchmark --policy "$deployed" --start-seed 1700000 --trials 10  # 빠른 검사
```

## 이전 정책과 같은 시드에서 비교하기

독립 복합 시험에 사용한 시작 시드와 두 정책을 그대로 지정한다. 아래 명령에는 앞 단계에서 정의한 WSL 변수들이 필요하다. `compare_paired`는 각 시드의 질량·마찰·초기 자세를 대조하고 성공률 차이와 두 정책의 성공 여부가 달랐던 회차 수를 출력한다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prior="$repo/Model/02_RobotLab_SAC_Release/policies/policy_release_1000.zip"
deployed="$repo/Model/02_RobotLab_SAC_Release/policies/policy_best.zip"
mkdir -p outputs
pair=$(mktemp -d "$PWD/outputs/paired_XXXXXXXX")
python -m pick_place.assess_million --policy "$prior" --out "$pair/prior" --start-seed 1453000000 --trials 6400 --workers 4  # 이전 배포 정책 평가
python -m pick_place.assess_million --policy "$deployed" --out "$pair/current" --start-seed 1453000000 --trials 6400 --workers 4  # 0 mm 정책을 동일한 조건에서 평가
python -m pick_place.compare_paired --baseline "$pair/prior" --candidate "$pair/current" --out "$pair/paired.json"  # 같은 시드끼리 성공·실패 비교
python -m pick_place.report_regions --baseline "$pair/prior" --candidate "$pair/current" --out "$pair/regions.csv"  # 질량·마찰과 초기 위치별로 비교
```

## 카메라 지연·누락과 물리 경계 시험

같은 배치 320개에서 카메라 지연 200 ms·누락률 15%, 큐브 질량 130%·마찰 65%, 두 조건의 동시 적용을 차례로 시험한다. 실행하면 각 조건의 성공 횟수/시도 횟수를 출력한다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prior="$repo/Model/02_RobotLab_SAC_Release/policies/policy_release_1000.zip"
deployed="$repo/Model/02_RobotLab_SAC_Release/policies/policy_best.zip"
mkdir -p outputs
stress=$(mktemp -d "$PWD/outputs/stress_XXXXXXXX")
python -m pick_place.assess_stress --policy "$prior" --out "$stress/prior" --trials 320 --workers 4  # 이전 정책으로 세 조건 평가
python -m pick_place.assess_stress --policy "$deployed" --out "$stress/current" --trials 320 --workers 4  # 같은 시드에서 현재 정책 평가
```

## 카메라 외부 보정 오차

동일 배치 320개에서 기본 복합 조건과 외부 보정 오차가 더해진 조건을 비교한다. 추가 오차는 작업판 기준점 주위 ±1.5° 회전과 무작위 방향 6 mm 평행 이동이다.

```bash
repo="$HOME/src/RobotLab"
cd "$repo/Simulation/02_RobotLab_SAC_Release"
source .venv/bin/activate
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
prior="$repo/Model/02_RobotLab_SAC_Release/policies/policy_release_1000.zip"
deployed="$repo/Model/02_RobotLab_SAC_Release/policies/policy_best.zip"
mkdir -p outputs
cal=$(mktemp -d "$PWD/outputs/calibration_XXXXXXXX")
python -m pick_place.assess_calibration --baseline "$prior" --candidate "$deployed" --out "$cal/results" --workers 4  # 두 정책의 보정 오차 민감도를 측정
python -m pick_place.assess_calibration --baseline "$prior" --candidate "$deployed" --out "$cal/landmarks" --workers 4 --landmark-check  # 네 표시점으로 보정한 뒤 같은 배치에서 현재 정책 재평가
python -m pick_place.assess_calibration --baseline "$prior" --candidate "$deployed" --out "$cal/installations" --workers 4 --installation-check --start-seed 1493000000  # 설치별 보정값 한 개를 고정해 8개 설치에서 각각 40회 평가
python -m pick_place.assess_calibration --baseline "$prior" --candidate "$deployed" --out "$cal/repeat32" --workers 4 --installation-check --start-seed 1503000000 --trials 1280  # 추가 설치 32개에서 각각 40회 평가
```

표시점 시험에서는 매 가상 설치에서 위치를 아는 네 점의 관측으로 회전과 평행 이동을 추정한다. 각 표시점 관측에 축별 표준편차 1 mm의 오차를 넣고, 학습에 쓰지 않은 두 점에서 위치 오차를 확인한다. 검출 지연·큐브 관측 잡음·질량·마찰과 성공 판정은 계속 적용한다.
