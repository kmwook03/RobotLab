# WSL 2 Ubuntu에서 모델 학습하기

[05 SAC Release · 그리퍼 개방 동작 개선](05_RobotLab_SAC_Release/README.md) — 01번 기반 4차원 직접 행동 정책. 기본 10/10, 고정 복합 312/320, 독립 복합 6,192/6,400 (96.75%).

각 README는 Windows PowerShell에서 Ubuntu를 여는 명령부터 시작한다. 이어지는 Bash 명령은 같은 터미널에서 한 줄씩 실행한다. 꺾쇠로 표시한 Ubuntu 배포판 이름을 선택하고, Windows 탐색기에서 RobotLab\Simulation 아래 학습할 모델 폴더를 선택해 Ctrl+Shift+C로 복사한 전체 경로를 입력한다. 각 안내의 `wslpath` 명령이 `C:\...`를 `/mnt/c/...`로 변환한다. Python 3.11 가상환경은 각 작업 폴더의 .venv에 생성한다.

| 단계별 안내 | 예상 시간 | 학습 범위 |
|---|---|---|
| [01 RobotLab SAC Original](01_RobotLab_SAC_Original/README.md) | 2시간 30분~3시간 30분 | CPU·8개 환경, SAC 100만 스텝 |
| [02 RobotLab SAC Placement](02_RobotLab_SAC_Placement/README.md) | 10~15분 | 기존 SAC 가중치에서 4단계 추가 학습 |
| [03 RobotLab PoseGuidedGrasp](03_RobotLab_PoseGuidedGrasp/README.md) | 1~3분 | 자세별 집기 후보 탐색과 40회 비교 |
| [04 RobotLab GraspRecovery](04_RobotLab_GraspRecovery/README.md) | 5~8분 | 첫 집기 후보 학습과 재집기 비교 |
| [05 RobotLab SAC Curriculum](05_RobotLab_SAC_Curriculum/README.md) | 약 7~8시간 (실측 처리 속도로 추정) | 특권 관측 선생 SAC 200만 스텝 → DAgger 증류 → 학생 SAC 50만 스텝 |

시간은 Core Ultra 9 285K의 WSL 2 Ubuntu를 기준으로 추정했다. 환경 설치와 최종 영상 렌더링은 별도다. 01번은 RTX 5070 Ti·환경 16개로 100만 스텝을 실행한 이전 기록도 있으며 학습에 2시간 37분 22초가 걸렸다.

[실습실에서 바로 실행할 모델](../Model/README.md)

## 배포 정책 복합 시험 결과

각 모델 README 하단에서 카메라 오차·질량·마찰을 함께 적용한 벤치마크를 실행할 수 있다. 기본 시험은 시드 1700000–1700319의 320회다. 빠른 검사는 같은 시험의 앞 10회다. 제출용 영상은 별도로 시드 0–9에서 녹화한다.

| 모델 | 기본 벤치마크 | 빠른 검사 |
|---|---:|---:|
| 01 SAC Original | 0/320 (0.0%) | 0/10 (0.0%) |
| 02 SAC Placement | 138/320 (43.1%) | 6/10 (60.0%) |
| 03 PoseGuidedGrasp | 274/320 (85.6%) | 9/10 (90.0%) |
| 04 GraspRecovery | 312/320 (97.5%) | 10/10 (100.0%) |
| 05 SAC Curriculum | 학습 전 (가중치 없음) | — |

05는 교과목 기준(RL 정책이 EE 이동·그리퍼 개폐를 직접 출력)에 맞춘 재설계다. 03·04는 규칙 기반 집기 동작의 파라미터를 고르는 방식이고, 02는 규칙 기반 정책을 모방 학습한 것이라 이 기준과 다르다.
