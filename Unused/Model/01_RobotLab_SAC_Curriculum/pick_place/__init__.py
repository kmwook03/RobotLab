"""RobotLab: single-cube pick-and-place with SAC (MuJoCo)."""

import os

# 환경 프로세스 여러 개가 3x3 선형대수마다 BLAS 스레드를 띄우면 서로 경합해 느려진다 (실측 약 1.7배 차이).
# numpy를 불러오기 전에 정해야 하므로 패키지 초기화에서 설정한다. 사용자가 이미 정한 값은 존중한다.
for _variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

# v1: 관측이 실제 상태 대신 perception 추정값 사용
# v2: 5차원 행동(손목 yaw를 정책이 결정), potential 보상, 커리큘럼 시작 상태, 특권 관측(teacher)
ENVIRONMENT_VERSION = "pick_place_v2"
