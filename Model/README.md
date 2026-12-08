# RobotLab 실습용 실행 폴더

[05 SAC Release · 그리퍼 개방 동작 개선](05_RobotLab_SAC_Release/README.md) — 01번 기반 4차원 직접 행동 정책. 기본 10/10, 고정 복합 312/320, 독립 복합 6,192/6,400 (96.75%).

아래에서 사용할 폴더 하나를 통째로 복사한다. 정책, 실행 코드, 로봇 형상, x86-64 Linux용 Python 3.11 런타임을 포함한다. Windows에서는 Ubuntu WSL을 열고, 각 모델 README의 명령을 한 줄씩 실행한다. 시뮬레이션 시드 0–9 평가와 영상 녹화 명령이 별도로 있다.

| 모델 | 기본 정책 | 독립 실행 평가 |
|---|---|---|
| [01 SAC Original](01_RobotLab_SAC_Original/) | `policies/policy_final.zip` | 0/10 |
| [02 SAC Placement](02_RobotLab_SAC_Placement/) | `policies/policy_best.zip` | 5/10 |
| [03 Pose Guided Grasp](03_RobotLab_PoseGuidedGrasp/) | `policies/policy.json` | 10/10 |
| [04 Grasp Recovery](04_RobotLab_GraspRecovery/) | `policies/policy.json` | 10/10 |

각 폴더를 저장소 밖에 복사하고 별도 사용자 캐시에서 시작해 Ubuntu WSL x86-64로 확인했다. runtime 안의 분할 파일은 첫 실행에 모두 필요하다. 학습 소스는 [Simulation](../Simulation/README.md), 기록과 영상은 [Doc](../Doc/README.md)에 있다. 실물용 카메라 보정과 장비 드라이버는 배정 장비에 맞춰 준비한다.


03·04 실물 경로는 실측 상태와 장비 제한을 준비해 `"$py" -Es -m field.field_preflight --state capture_01/state.json --limits site_limits.json`으로 무구동 점검한다.

Windows에서는 사용할 모델 폴더 전체를 쓰기 가능한 위치에 복사한다. 각 README 하단에는 Windows 경로 붙여넣기부터 오프라인 Python 준비, 평가와 녹화까지 직접 실행하는 WSL 명령이 있다. `policies/`는 학습된 정책, `config/`는 설정, `models/`는 MuJoCo 자산, `runtime/`은 분할 실행 환경이다. 03·04의 현장 도구는 `field/`에 있다.
