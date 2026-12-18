# Model · 실물 실행 파일

**최종 모델: [01v3 · PPO, 그리퍼 45°](01v3_RobotLab_PPO/README.md)의 `policies/v3_ft_policy_final.zip`** (2026-12-18 확정)

현장 실행은 저장소 루트의 `field_run.sh` 하나로 한다. 실행 코드와 설정은 `Simulation/01v3_RobotLab_PPO/`에 있다.

| 파일 | 내용 |
|---|---|
| `policies/v3_ft_policy_final.zip` | 배포용 actor (실물 7회 중 4회 성공, 잡기 7/7) |
| `policies/v3_ft_policy_best.zip` | 같은 학습의 검증 최고점 (6M step) |
| `policies/v3_ft_ppo_final.zip` | 이어 학습용 전체 PPO 모델 |
| `results/v3_ft/` | 학습 진행, 검증 기록, 설정 |

이전 모델(01, 01v2, 02~05)과 01v3의 후속 시도(`v3_release`, `v3_regrasp`)는 [Unused](../Unused/)로 옮겼다. 후속 시도는 시뮬레이션 점수는 비슷했지만 실물에서 더 나빴다 (`v3_release` 2/6, `v3_regrasp` 0/4). 분석은 [01v3 README](../Simulation/01v3_RobotLab_PPO/README.md)에 있다.
