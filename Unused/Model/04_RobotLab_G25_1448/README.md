# 04 · G25-1448 · 배포 정책

수평 운반과 하강 경로를 비교한다. 03과 비교하면 수평 편차는 작지만 첫 파지 성공은 적다. 독립 시험에서 697/736회(94.70%) 완주했고 531회는 재시도 없이 성공했다.

## PC에서 먼저 확인하기

[저장소의 WSL 평가 환경](../../README.md)에서 `04`을 선택한다. 이 폴더만 복사했다면 Python 3.11과 가상환경을 준비한 뒤 폴더 안에서 실행한다.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-robot.txt opencv-python==4.11.0.86
python -m pytest -q tests  # 센서 재생으로 행동과 관절 목표 대조
python -m pick_place.check_field_replay --policy policies/policy_best.zip --seeds 0-9 --calibrated-inputs  # 모의 카메라 보정과 행동 일치 확인
python -m pick_place.evaluate --policy policies/policy_best.zip --seeds 0-9 --output-dir outputs/check  # 기본 10회 평가
MUJOCO_GL=egl python -m pick_place.record_video --policy policies/policy_best.zip --seeds 0-9 --no-preview --output outputs/video/simulation.mp4  # 기본 시드 영상 생성
```

## Jetson 실습

1. [ONESHOT](../../ONESHOT.md) 0~2절에서 공통 드라이버와 YOLO 환경을 준비한다. 02 전용 복사 단계는 건너뛴다. 12 mm 설정과 메시, 관측 사양이 이 폴더에 들어 있다.
2. 3~6절에서 YOLO 탐지, 카메라 보정, 관절 순서와 영점을 확인한다. `robot_params.yaml`은 02의 초기값 사본이다. 처짐 보정 초기값은 `sag_comp_gain=0.3`, `sag_comp_max_rad=0.10`이다. 해당 팔에서 확인한 값을 적용한다.
3. 7절에서 **04**을 선택한다. 새 터미널에서 아래 명령으로도 미리보기 노드를 띄울 수 있다. 기존 정책 노드를 먼저 종료한다.

```bash
source ~/RobotLab/field_setup.bash 04 &&
python -m pick_place.ros_node --ros-args --params-file robot_params.yaml -p policy:="$policy" -p dry_run:=true  # 관절 목표만 발행
```

4. 7절의 상태와 목표 검사를 통과한 다음 8절로 진행한다. 이 정책의 실물 성능은 아직 확인되지 않았다.

정책 파일은 `policies/policy_best.zip`이다. 다른 번호도 파일명이 같으므로 폴더와 함께 구분한다.

[배포](../../Model/04_RobotLab_G25_1448/README.md) · [추가 학습](../../Simulation/04_RobotLab_G25_1448/README.md) · [평가 기록](../../Doc/04_RobotLab_G25_1448/README.md)
