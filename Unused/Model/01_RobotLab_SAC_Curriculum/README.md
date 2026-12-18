# 01 · SAC Curriculum 학생 정책

**실물 실행** · [ONESHOT](../../ONESHOT.md)에서 01을 선택한다. 배포 가중치는 `policies/asym_s13_v4l_policy_best.zip`이다 (끌기 판정과 선생 `teacher_s13_v4_long`으로 다시 만든 학생, 큐브를 들어 올려 옮긴다). 이전 기본 `asym_s13_v2_speed_policy_final.zip`(큐브를 작업면에 끄는 경향)과 `asym_s13_v1_policy_best.zip`도 비교용으로 함께 둔다. 20 Hz로 카메라 추정값과 실측 관절·부하를 받아 손끝 XYZ, 손목 회전, 그리퍼를 제어한다.

Jetson에서 [ONESHOT 2절](../../ONESHOT.md)까지 마친 뒤 새 터미널에서 가중치와 설정을 확인한다.

```bash
source ~/RobotLab/field_setup.bash 01 &&
pwd && ls -lh "$policy" robot_params.yaml
```

- [Jetson 설치·관절 영점·준비 자세·정지 상세](실물_운용_가이드.md)
- [WSL에서 교사와 학생 학습](../../Simulation/01_RobotLab_SAC_Curriculum/README.md)
- [평가·영상 기록](../../Doc/01_RobotLab_SAC_Curriculum/README.md)
