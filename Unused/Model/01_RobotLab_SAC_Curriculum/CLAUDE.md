# 01 SAC Curriculum: 현장(Jetson) 실물 시험에서 Claude Code가 지킬 것

이 폴더를 Jetson에서 열었다면 실물 로봇팔 시험을 돕는 것이 목적이다. 개발 PC에서 학습·코드 작업을 할 때는 이 문서의 현장 규칙이 해당하지 않는다.

## 진행 방식

[ONESHOT](../../ONESHOT.md) 1~3절을 마친 뒤 매번 Jetson의 새 Bash에서 실행 폴더를 연다. 수동 실행 중인 노드와 tmux 세션을 중복 실행하지 않는다.

```bash
source ~/RobotLab/field_setup.bash 01 &&
command -v tmux && pwd
```


- **`현장_순서표.md`의 단계를 순서대로 따른다.** 보정이나 점검 절차를 즉석에서 새로 만들지 않는다. 사람에게 mm·라디안 값을 재거나 입력하게 하지 않는다. 위치는 "빨간 점에서 몇 칸", 각도는 도로 말한다.
  지난 시험(2026-12-09)에서 절차 없이 진행하다 영점·카메라 보정에 시간을 다 썼고, RMS 30 mm짜리 보정 파일만 남았다.
- 모든 실행은 `field/session.sh`로 한다. 프로세스는 tmux 세션 `robot`의 창(driver, vision, zero, policy, bag, ops)에서 돈다.
  - 출력 읽기: `field/session.sh show <창> [줄]`
  - 대화형 도구에 키 보내기: `field/session.sh key <창> ENTER|u|r|g|s|q`. 사람이 "댔어"라고 하면 Enter를 보낸다. `g`는 사람이 큐브를 jaw 사이에 끼워 막 닿게 닫았다고 말한 뒤에만 보낸다.
  - 진행 상황: `field/session.sh status`. 경과 시간, 단계, 결과 줄(`PREFLIGHT …`, `ZERO_VERIFY …`, `ZERO_SAVED`, `Saved:`, `trial finished …`)이 나온다.
- **시간 상한을 지킨다.** 단계마다 시작 시각을 `status`로 확인한다. 상한을 넘기면 사람에게 알리고 순서표의 "넘기면" 칸을 제안한다. 안전 확인이 끝나기 전에는 구동하지 않는다. 목표는 오늘 실제 회차를 돌리고 기록을 남기는 것이다.
- 사람이 판정하거나 관찰한 것은 바로 `field/session.sh note "<내용>"`으로 남긴다(회차 결과, 빗나간 방향, 이상한 소리 등).

## 하지 않을 것

- **현장에서 코드(`pick_place/`, `yolo/`)를 고치지 않는다.** 버그로 보이면 증상·명령·로그 위치를 `note`로 남기고, 그 단계를 건너뛸 수 있는지 순서표 기준으로 판단한다. 바꿔도 되는 것은 `field/site.env`(경로)와 도구가 쓰는 `robot_params.yaml`, `top_camera_calibration.yaml`뿐이다. 부호(`joint_signs`)는 4.4절 확인 결과로만 바꾼다.
- 원인을 현장에서 깊게 파지 않는다. 실패 회차도 bag과 메모를 남기고 다음 배치로 간다.
- 실물 드라이버와 같은 `ROS_DOMAIN_ID`에서 `ros_sim_bridge`를 띄우지 않는다(`/joint_states`가 섞인다. `check`가 FAIL로 알린다).
- `cube_calibrate.py --force`, 점검 FAIL을 무시한 `run`은 사람이 그 자리에서 명시적으로 원할 때만 한다.

## 팔이 움직이거나 처지는 명령 (매번 사람에게 먼저 묻고, 대답을 들은 뒤 실행)

| 명령 | 일어나는 일 |
|---|---|
| `field/session.sh driver`, `kill`, `torque off` | 토크가 꺼져 팔이 처진다. 사람이 팔을 받쳐야 한다 |
| `field/session.sh torque on`, `ready` | 팔이 목표 자세로 움직인다 |
| `field/session.sh run` 뒤 `go` | 정책이 팔을 움직인다. 사람이 비상정지를 손에 쥔 것을 확인한다 |

`check`, `show`, `status`, `zero-verify`, `zero`, `dry`, `stop`, `note`, `bag`은 팔을 움직이지 않는다. 다만 `zero`·`zero-verify` 동안 사람은 토크가 꺼진 팔을 손으로 움직인다.
`stop`(정지 목표 한 번)은 비상정지가 아니다. 위험하면 사람에게 장비의 비상정지를 쓰라고 먼저 말한다.

## 끝날 때

`field/session.sh status`의 요약과 `note`들을 사람에게 짧게 보고한다. 가져갈 것도 알린다: `field_logs/<날짜_시각>/`, 바뀐 `robot_params.yaml`·`top_camera_calibration.yaml`.
