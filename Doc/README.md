# 모델별 문서와 영상

[05 SAC Release · 그리퍼 개방 동작 개선](05_RobotLab_SAC_Release/README.md) — 01번 기반 4차원 직접 행동 정책. 기본 10/10, 고정 복합 312/320, 독립 복합 6,192/6,400 (96.75%).

영상은 MuJoCo 시뮬레이션 녹화본이다. 성공 횟수는 각 모델의 지정 시드 0~9 기준이다.

| 모델 | 모델 설명·평가 기록 | 시연 영상 | 성공 |
|---|---|---|---:|
| 01 SAC Original | [모델 설명](01_RobotLab_SAC_Original/README.md) | [10회 영상](01_RobotLab_SAC_Original/simulation.mp4) | 0/10 |
| 02 SAC Placement | [모델 설명](02_RobotLab_SAC_Placement/README.md) | [10회 영상](02_RobotLab_SAC_Placement/simulation.mp4) | 5/10 |
| 03 Pose Guided Grasp | [모델 설명](03_RobotLab_PoseGuidedGrasp/README.md) | [10회 영상](03_RobotLab_PoseGuidedGrasp/simulation.mp4) | 10/10 |
| 04 Grasp Recovery | [모델 설명](04_RobotLab_GraspRecovery/README.md) | [10회 영상](04_RobotLab_GraspRecovery/simulation.mp4) | 10/10 |


04번의 [재집기 비교 영상](04_RobotLab_GraspRecovery/experiment/recovery_example.mp4)은 같은 시드에서 한 번 더 집는 동작을 보여준다. [복합 조건 시험](04_RobotLab_GraspRecovery/experiment/recovery/holdout.csv)은 카메라·질량·마찰을 함께 변화시킨 별도 기록이다.
