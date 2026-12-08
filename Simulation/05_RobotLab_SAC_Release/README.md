# 05 RobotLab SAC Release · 학습

**소요 시간**은 100만 환경 스텝 SAC 단계에서 CPU 실측 54.7분이었다. 시연 전처리, 초기화, 개방 동작 탐색 및 평가는 별도다.

이 모델은 01번을 기반으로 한다. 매 제어 주기에 센서 이력으로 손끝 XYZ 이동량과 그리퍼 개폐를 직접 출력한다. 수업의 MuJoCo 로봇 모델과 Gymnasium 환경·관측·보상·평가 구성을 사용한다. 손목은 기존 IK 제어기의 큐브 방향 정렬을 사용한다. 같은 저장소의 05 SAC Curriculum은 손목 yaw까지 출력하는 별도 실험이다.

## 1. WSL 작업 폴더와 Python 3.11 준비

저장소 전체를 받은 뒤 탐색기에서 이 Simulation 하위 폴더를 선택해 Ctrl+Shift+C로 경로를 복사한다. Ubuntu WSL에서 아래 명령을 실행하고 경로를 붙여넣는다. 01번 배포 가중치는 저장소에서 읽는다.

```bash
IFS= read -r -p '학습 폴더의 Windows 경로: ' sim_win
sim=$(wslpath -u "${sim_win//\"/}")
initial=$(realpath "$sim/../../Model/01_RobotLab_SAC_Original/policies/policy_final.zip")
deployed=$(realpath "$sim/../../Model/05_RobotLab_SAC_Release/policies/policy_best.zip")
work=$(mktemp -d "$HOME/robotlab-release-XXXXXXXX")
cp -a "$sim/." "$work/"
cd "$work"
```

Python 3.11이 없으면 시스템 Python으로 설치용 가상환경을 만든 뒤 uv로 3.11을 준비한다. Ubuntu에서 venv 모듈이 빠졌다면 먼저 `sudo apt install python3-venv`를 실행한다.

```bash
python3 -m venv .bootstrap
.bootstrap/bin/python -m pip install uv
.bootstrap/bin/uv python install 3.11
.bootstrap/bin/uv venv --python 3.11 --seed .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

## 2. 시연 초기화와 온라인 SAC 학습

`demonstrations/`에는 실제 초기화에 사용한 시연 배치 40개가 있다. 같은 터미널에서 한 줄씩 실행한다.

```bash
mkdir -p outputs
run=$(mktemp -d "$PWD/outputs/release_XXXXXXXX")
python -m pick_place.fit_sensor_tree --data demonstrations --output "$run/forest.npz" --split-distance --robust-pose  # 관측 이력에서 동작 단계 전환 학습
python -m pick_place.fit_pose_heads --initial "$initial" --memory "$run/forest.npz" --data demonstrations --out "$run/initial"  # 01번 정책에서 손끝·그리퍼 출력 초기화
python -m pick_place.train_history_sac --initial "$run/initial/policy_best.zip" --data demonstrations --out "$run/sac" --guarded --online --seed 804 --device cpu  # 실제 환경 전이 100만 개와 SAC 업데이트 30,000회
python -m pick_place.search_release --release-motion --initial "$run/sac/policy_final.zip" --out "$run/release" --rounds 5 --seed 808 --workers 2  # 개방 시점과 손끝 이동을 보상으로 추가 탐색
```

## 3. 평가와 녹화

```bash
python -m pick_place.assess_million --policy "$run/release/policy_best.zip" --out "$run/test" --workers 2  # 이번 학습 결과로 기본 10회와 복합 320회 평가
python -m pick_place.record_video --policy "$run/release/policy_best.zip" --seeds 0-9 --output "$run/video/simulation.mp4"  # 시드 10회의 전체 동작 녹화
```

기존 배포 정책 영상 경로는 `Doc/05_RobotLab_SAC_Release/recording/simulation.mp4`다.

## 추가 실험 · 카메라 오차·큐브 질량·접촉 마찰 복합 시험

한 회차에 세 조건을 함께 바꾼다. 위치와 각도에 오차가 섞인 관측을 정책에 주고, 성공 여부는 시뮬레이터의 실제 큐브와 그리퍼 상태로 판정한다. 배포 정책은 고정 복합 시험에서 293/320, 별도 시드에서 47,266/52,160을 기록했다. 아래 명령은 매 회차 누적 성공/시도 횟수를 출력한다.

```bash
python -m pick_place.benchmark --policy "$deployed" --start-seed 1700000 --trials 320  # 기본 복합 벤치마크
python -m pick_place.benchmark --policy "$deployed" --start-seed 1700000 --trials 10  # 빠른 검사
```
