#!/usr/bin/env bash
# 현장 실행 스크립트: 모든 프로세스를 tmux 세션 "robot"의 이름 붙은 창에서 돌리고, 창마다 로그를 남긴다.
# 사람은 tmux 창을 직접 보고, Claude Code는 show(출력 읽기)·key(키 보내기)로 같은 창을 다룬다.
#
#   field/session.sh start            세션 시작: 카메라 검출 실행, 드라이버 명령은 입력만 해 둠 (Enter 전 팔을 받친다)
#   field/session.sh driver           드라이버 실행 (시작할 때 토크가 꺼진다: 팔을 손으로 받친 뒤)
#   field/session.sh check            현장 점검 (preflight, 약 10초, 로봇을 움직이지 않음)
#   field/session.sh zero-verify      저장된 영점 확인 (3곳 터치)        field/session.sh zero   영점 보정 (6–8곳 터치)
#   field/session.sh calib            카메라 보정 (검출 노드를 멈추고 cube_calibrate.py, 끝나면 vision-restart)
#   field/session.sh calib-check      카메라 확인 화면 (cube_calibrate.py --check)
#   field/session.sh vision-restart   보정 파일 반영: colcon build 후 cube_vision 다시 실행
#   field/session.sh torque on|off    기본 드라이버 토크 켜기/끄기 (/safety/torque_enable, 끄면 팔이 처진다)
#   field/session.sh ready            준비 자세로 목표 한 번 보내기 (팔이 움직인다)
#   field/session.sh dry | run        정책 노드 시작 (dry = 목표 미리보기만, run = 실제 /joint_targets)
#   field/session.sh go | stop        회차 시작 (/policy_runner/enable true) | 정지 (false)
#   field/session.sh bag <이름>       회차 기록 시작 (bag 창)          field/session.sh bag-stop
#   field/session.sh show <창> [줄]   창 출력 마지막 N줄 (기본 40)     field/session.sh key <창> <키|ENTER>
#   field/session.sh note "<내용>"     사람 판정·관찰 기록 (예: "trial_01 성공", "trial_02 큐브 옆을 빗나감")
#   field/session.sh status           경과 시간과 단계별 결과 줄 (로그에서)
#   field/session.sh kill             세션 종료 (드라이버가 토크를 끈다: 팔을 받친 뒤)
#
# 창: driver, vision, zero, policy, bag, ops.  로그: field_logs/<날짜_시각>/<창>.log (현재 세션은 field_logs/current)
set -euo pipefail

FIELD_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
POLICY_DIR="$(dirname "$FIELD_DIR")"
SESSION=robot
LOG_ROOT="$POLICY_DIR/field_logs"
LOG_DIR="$LOG_ROOT/current"
# shellcheck source=/dev/null
source "$FIELD_DIR/site.env"
# start가 정한 경로를 세션 동안 그대로 쓴다 (명령마다 셸이 새로 떠서 환경변수가 이어지지 않으므로)
if [[ "${1:-}" != start && -f "$LOG_DIR/resolved.env" ]] && tmux has-session -t "$SESSION" 2>/dev/null; then
    # shellcheck source=/dev/null
    source "$LOG_DIR/resolved.env"
fi

if [[ -z "${POLICY}" ]]; then
    for p in "$POLICY_DIR/policies/asym_s13_v4l_policy_best.zip" \
             "$POLICY_DIR/../../Doc/01_RobotLab_SAC_Curriculum/policies/asym_s13_v4l_policy_best.zip" \
             "$POLICY_DIR/policies/asym_s13_v2_speed_policy_final.zip" \
             "$POLICY_DIR/../../Doc/01_RobotLab_SAC_Curriculum/policies/asym_s13_v2_speed_policy_final.zip" \
             "$POLICY_DIR/policies/asym_s13_v1_policy_best.zip" \
             "$POLICY_DIR/../../Doc/01_RobotLab_SAC_Curriculum/policies/asym_s13_v1_policy_best.zip"; do
        [[ -f "$p" ]] && POLICY="$(cd "$(dirname "$p")" && pwd)/$(basename "$p")" && break
    done
fi
PARAMS="$POLICY_DIR/robot_params.yaml"

domain_line() { echo "export ROS_DOMAIN_ID=$ROS_DOMAIN_ID ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_fastrtps_cpp; "; }
POLICY_ENV="$(domain_line)source '$ROS_SETUP' && source '$POLICY_VENV/bin/activate' && export PYTHONDONTWRITEBYTECODE=1 && cd '$POLICY_DIR'"
ENVDRV="$POLICY_ENV && source '$DRIVER_SETUP'"
ENVYOLO="$(domain_line)source '$ROS_SETUP' && source '$YOLO_VENV/bin/activate' && cd '$YOLO_DIR' && source install/local_setup.bash"
VISION_LAUNCH="env -u DISPLAY ros2 launch cube_vision cube_vision.launch.py python_executable:=\"\$(command -v python3)\" config_path:='$YOLO_DIR/yolo_vision/config/vision.yaml' model_path:='$YOLO_DIR/yolo_vision/models/vision_pose_best.pt' cube_config_path:='$YOLO_DIR/cube_vision/config/cube_pose.yaml' calibration_path:='$YOLO_DIR/cube_vision/config/top_camera_calibration.yaml'"
VISION_BUILD="colcon build --base-paths yolo_vision cube_vision --symlink-install --packages-select yolo_vision cube_vision && source install/local_setup.bash"
POLICY_ARGS="--ros-args --params-file '$PARAMS'"

die() { echo "오류: $*" >&2; exit 1; }
need_session() { tmux has-session -t "$SESSION" 2>/dev/null || die "세션이 없다. 먼저 field/session.sh start"; }
send() { tmux send-keys -t "$SESSION:$1" "$2" Enter; }            # 창에 명령 입력 + Enter
type_only() { tmux send-keys -t "$SESSION:$1" "$2"; }               # 입력만 (Enter는 사람이)
interrupt() { tmux send-keys -t "$SESSION:$1" C-c; sleep 1; }
run_policy_command() { bash -c "$POLICY_ENV && $1"; }                                 # 이 셸에서 바로 (출력이 호출한 쪽으로)
mark() { echo "[$(date +%H:%M:%S)] $*" >> "$LOG_DIR/steps.log"; }

preconditions() {
    command -v tmux >/dev/null || die "tmux가 없다: sudo apt install tmux"
    [[ -f "$ROS_SETUP" ]] || die "ROS_SETUP 없음: $ROS_SETUP (field/site.env)"
    [[ -f "$DRIVER_SETUP" ]] || die "DRIVER_SETUP 없음: $DRIVER_SETUP (field/site.env)"
    [[ -f "$POLICY_VENV/bin/activate" ]] || die "정책 venv 없음: $POLICY_VENV (운용 가이드 2.2)"
    [[ -n "${YOLO_DIR}" && -d "$YOLO_DIR/cube_vision" ]] || die "YOLO_DIR를 찾지 못했다 (field/site.env)"
    [[ -f "$YOLO_VENV/bin/activate" ]] || die "비전 venv 없음: $YOLO_VENV"
    [[ -f "$YOLO_DIR/install/local_setup.bash" ]] || die "비전 빌드 필요 (ONESHOT 2-2)"
    [[ -n "${POLICY}" && -f "$POLICY" ]] || die "정책 파일 없음 (field/site.env POLICY)"
    [[ -f "$PARAMS" ]] || die "robot_params.yaml 없음: $PARAMS"
}

cmd="${1:-help}"; shift || true
case "$cmd" in
start)
    preconditions
    tmux has-session -t "$SESSION" 2>/dev/null && die "세션이 이미 있다 (show/status로 확인, 다시 하려면 kill)"
    stamp="$(date +%Y%m%d_%H%M)"
    mkdir -p "$LOG_ROOT/$stamp"
    ln -sfn "$stamp" "$LOG_DIR"
    { for v in ROS_SETUP DRIVER_SETUP YOLO_DIR YOLO_VENV POLICY_VENV POLICY; do printf '%s=%q\n' "$v" "${!v}"; done
      [[ -n "${ROS_DOMAIN_ID:-}" ]] && printf 'export ROS_DOMAIN_ID=%q\n' "$ROS_DOMAIN_ID"; } > "$LOG_DIR/resolved.env"
    tmux new-session -d -s "$SESSION" -n driver -x 200 -y 50
    for w in vision zero policy bag ops; do tmux new-window -d -t "$SESSION" -n "$w"; done
    for w in driver vision zero policy bag ops; do
        tmux pipe-pane -o -t "$SESSION:$w" "cat >> '$LOG_ROOT/$stamp/$w.log'"
    done
    send driver "$ENVDRV"
    type_only driver "python -m pick_place.arm_driver_load"
    send vision "$ENVYOLO && $VISION_LAUNCH"
    for w in zero policy ops; do send "$w" "$POLICY_ENV"; done
    send bag "$POLICY_ENV && mkdir -p '$LOG_ROOT/$stamp/bags' && cd '$LOG_ROOT/$stamp/bags'"
    mark "session start (policy=$POLICY, yolo=$YOLO_DIR, venv=$YOLO_VENV, domain=${ROS_DOMAIN_ID:-default})"
    echo "세션 robot 시작. 로그: $LOG_ROOT/$stamp"
    echo "카메라 검출은 실행 중. 드라이버는 driver 창에 입력만 해 두었다: 팔을 손으로 받친 뒤 field/session.sh driver"
    echo "사람이 보려면: tmux attach -t robot  (창 이동 Ctrl-b 숫자, 빠져나오기 Ctrl-b d)"
    ;;
driver)
    need_session; tmux send-keys -t "$SESSION:driver" Enter; mark "driver start"
    echo "드라이버 시작 (토크 꺼짐). 확인: field/session.sh show driver"
    ;;
check)
    need_session; mark "preflight"
    set +e
    run_policy_command "python -m pick_place.preflight $POLICY_ARGS -p policy:='$POLICY' -p log_dir:='$LOG_DIR' \
        ${YOLO_DIR:+-p calibration_file:='$YOLO_DIR/cube_vision/config/top_camera_calibration.yaml'}" 2>&1 \
        | grep -v '^\[INFO\]' | tee -a "$LOG_DIR/preflight.log"
    code=${PIPESTATUS[0]}; set -e
    mark "preflight exit $code"; exit "$code"
    ;;
zero-verify)
    need_session; interrupt zero; send zero "python -m pick_place.zero_calibrate $POLICY_ARGS -p params_file:='$PARAMS' -p verify:=true"
    mark "zero verify start"; echo "zero 창에서 확인 모드 시작. 터치마다 field/session.sh key zero ENTER"
    ;;
zero)
    need_session; interrupt zero; send zero "python -m pick_place.zero_calibrate $POLICY_ARGS -p params_file:='$PARAMS'"
    mark "zero calibrate start"; echo "zero 창에서 보정 모드 시작. 터치마다 key zero ENTER, 저장 key zero s, 그리퍼 영점 key zero g, 끝 key zero q"
    ;;
calib|calib-check)
    need_session; interrupt vision
    flag=""; [[ "$cmd" == calib-check ]] && flag="--check"
    send vision "$ENVYOLO && python3 cube_calibrate.py $flag"
    mark "$cmd start (cube_vision 검출 노드 정지)"
    echo "vision 창에서 cube_calibrate.py $flag 실행 (Jetson 모니터에 전체 화면). 끝나면 field/session.sh vision-restart"
    ;;
vision-restart)
    need_session; interrupt vision; send vision "$ENVYOLO && $VISION_BUILD && $VISION_LAUNCH"
    mark "vision restart (build)"; echo "cube_vision 다시 빌드·실행. field/session.sh show vision 으로 확인"
    ;;
torque)
    need_session; value="${1:?on 또는 off}"; [[ "$value" == on ]] && b=true || b=false
    type=$(run_policy_command "ros2 topic type /safety/torque_enable 2>/dev/null" || true)
    [[ "$type" == "std_msgs/msg/Bool" ]] || die "/safety/torque_enable 형식이 '$type' (드라이버가 꺼졌거나 Bool이 아님). 드라이버 상태와 토픽을 확인한다"
    run_policy_command "ros2 topic pub --once /safety/torque_enable std_msgs/msg/Bool '{data: $b}' >/dev/null"
    mark "torque $value"; echo "토크 $value 보냄. 확인: field/session.sh show driver"
    ;;
note)
    need_session; mark "NOTE ${*:?내용이 필요하다}"; echo "기록함"
    ;;
ready)
    need_session
    run_policy_command "python - '$PARAMS' <<'PY'
import sys, numpy as np, yaml, rclpy, time
from sensor_msgs.msg import JointState
from pick_place.env import load_config
p = yaml.safe_load(open(sys.argv[1]))['/**']['ros__parameters']
task = load_config()['task']
ready = np.array(task['robot']['ready_qpos'], float); ready[5] = task['gripper']['open_rad']
q_real = (ready - np.array(p['joint_offsets'])) / np.array(p['joint_signs'])
rclpy.init(); n = rclpy.create_node('send_ready'); pub = n.create_publisher(JointState, '/joint_targets', 10)
time.sleep(1.0)
m = JointState(); m.name = list(p['joint_names']); m.position = [float(v) for v in q_real]; pub.publish(m)
time.sleep(0.5); print('준비 자세 목표 보냄:', dict(zip(m.name, [round(v, 3) for v in m.position])))
n.destroy_node(); rclpy.shutdown()
PY"
    mark "ready pose sent"
    ;;
dry|run)
    need_session; interrupt policy
    dry=true; [[ "$cmd" == run ]] && dry=false
    send policy "python -m pick_place.ros_node $POLICY_ARGS -p policy:='$POLICY' -p dry_run:=$dry"
    mark "policy node start dry_run=$dry"
    echo "policy 창에서 정책 노드 시작 (dry_run=$dry). 회차 시작: field/session.sh go"
    ;;
go|stop)
    need_session; value=true; [[ "$cmd" == stop ]] && value=false
    run_policy_command "ros2 topic pub --once /policy_runner/enable std_msgs/msg/Bool '{data: $value}' >/dev/null"
    mark "enable $value"; echo "enable $value 보냄. 결과: field/session.sh show policy"
    ;;
bag)
    need_session; name="${1:?bag 이름이 필요하다 (예: trial_01)}"
    interrupt bag
    send bag "ros2 bag record -o '$name' /joint_states /joint_targets /vision/cube/pose /policy_runner/status /policy_runner/action"
    mark "bag start $name"; echo "기록 시작: $LOG_DIR/bags/$name"
    ;;
bag-stop)
    need_session; interrupt bag; mark "bag stop"; echo "기록 정지"
    ;;
show)
    need_session; w="${1:?창 이름 (driver vision zero policy bag ops)}"; lines="${2:-40}"
    tmux capture-pane -p -J -t "$SESSION:$w" -S -1000 | sed 's/[[:space:]]*$//' | grep -v '^$' | tail -n "$lines"
    ;;
key)
    need_session; w="${1:?창 이름}"; k="${2:-ENTER}"
    if [[ "$k" == ENTER ]]; then tmux send-keys -t "$SESSION:$w" Enter; else tmux send-keys -t "$SESSION:$w" "$k" Enter; fi
    sleep 1.5; tmux capture-pane -p -J -t "$SESSION:$w" | sed 's/[[:space:]]*$//' | grep -v '^ *\[터치' | grep -v '^$' | tail -n 8
    ;;
status)
    [[ -f "$LOG_DIR/steps.log" ]] || die "기록 없음 (start 전)"
    first=$(head -1 "$LOG_DIR/steps.log" | cut -c2-9)
    start_s=$(date -d "$first" +%s); echo "세션 시작 $first, 경과 $(( ($(date +%s) - start_s) / 60 ))분"
    echo "--- 단계 ---"; cat "$LOG_DIR/steps.log"
    echo "--- 결과 줄 ---"
    grep -hE "PREFLIGHT (PASS|WARN|FAIL)|ZERO_(VERIFY|SOLVE|SAVED|GRIPPER_SAVED)|^RMS .* mm over|Saved: |저장하지 않았습니다|trial (started|finished)|stopped:" \
        "$LOG_DIR"/*.log 2>/dev/null | tail -n 20 || true
    ;;
kill)
    need_session; mark "session kill"; tmux kill-session -t "$SESSION"; echo "세션 종료 (드라이버 종료 시 토크 해제)"
    ;;
*)
    sed -n '2,26p' "$0"
    ;;
esac
