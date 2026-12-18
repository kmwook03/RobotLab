"""RobotLab: single-cube pick-and-place with asymmetric PPO (MuJoCo)."""

import os

# 환경 프로세스 여러 개가 3x3 선형대수마다 BLAS 스레드를 띄우면 서로 경합해 느려진다 (실측 약 1.7배 차이).
# numpy를 불러오기 전에 정해야 하므로 패키지 초기화에서 설정한다. 사용자가 이미 정한 값은 존중한다.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

# 01과 행동 형식(5차원)·판정·카메라 모델은 같고 관측·제어기(처짐 보정 포함)·보상이 다르다. 01 정책과 섞어 쓸 수 없다.
ENVIRONMENT_VERSION = "pick_place_01v2"
