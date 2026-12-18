#!/usr/bin/env bash
# 현장 실행 한 번에: 카메라 → 팔 드라이버 → 정책(01v3 v3_ft) → 기록(bag) → 회차 메뉴(준비 자세·시작·정지·토크).
#
#   ./field_run.sh              실물 실행
#   ./field_run.sh --dry-run    미리보기 (정책이 목표를 계산만 하고 팔은 움직이지 않음, 토크 메뉴 없음)
#   ./field_run.sh --no-bag     bag 기록 없이
#
# 이미 켜져 있는 카메라·드라이버는 그대로 쓰고, 이 스크립트가 켠 것만 끝낼 때 끈다.
# 모든 출력은 field_logs/session_<시각>/ 에 남는다 (camera.log, driver.log, node.log, bag/, summary.txt).
# set -u는 쓰지 않는다: ROS setup.bash가 정의 안 된 변수를 참조한다.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
DRY=false; BAG=true; TORQUE=false   # TORQUE: 이 스크립트에서 토크를 켰는지 (드라이버는 토크를 끈 채 시작한다)
for arg in "$@"; do
    case "$arg" in
        --dry-run) DRY=true ;;
        --no-bag) BAG=false ;;
        -h|--help) sed -n 2,9p "$0"; exit 0 ;;
        *) echo "알 수 없는 옵션: $arg (--dry-run, --no-bag)" >&2; exit 2 ;;
    esac
done

export PYTHONUNBUFFERED=1 RCUTILS_LOGGING_BUFFERED_STREAM=1

# shellcheck source=/dev/null
source "$ROOT/field_setup.bash" check || { echo "환경 준비 실패 (field_setup.bash check)" >&2; exit 1; }
cd "$ROOT" || exit 1

say()  { printf '\033[1;36m[현장]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[주의]\033[0m %s\n' "$*"; }
fail() { printf '\033[1;31m[실패]\033[0m %s\n' "$*" >&2; }
ask()  { local reply; read -r -p "$1 [y/N] " reply; [[ "$reply" == [yY]* ]]; }

STARTED=()          # 이 스크립트가 켠 프로세스 그룹: "이름:pid"
start_bg() {        # start_bg 이름 로그 명령...
    local name="$1" log="$2"; shift 2
    setsid bash -c "$*" >"$log" 2>&1 < /dev/null &
    STARTED+=("$name:$!")
    say "$name 시작 (pid $!, 로그 ${log#"$ROOT"/})"
}
stop_bg() {         # stop_bg 이름: SIGINT 후 최대 10초 기다리고, 남으면 SIGTERM
    local entry pid
    for entry in "${STARTED[@]}"; do
        [[ "${entry%%:*}" == "$1" ]] || continue
        pid="${entry##*:}"
        kill -0 "$pid" 2>/dev/null || return 0
        kill -INT -- "-$pid" 2>/dev/null
        for _ in $(seq 20); do kill -0 "$pid" 2>/dev/null || break; sleep 0.5; done
        kill -0 "$pid" 2>/dev/null && kill -TERM -- "-$pid" 2>/dev/null
        say "$1 종료"
    done
}
started() { local e; for e in "${STARTED[@]}"; do [[ "${e%%:*}" == "$1" ]] && return 0; done; return 1; }
running() { pgrep -f "$1" >/dev/null; }
wait_topic() {      # wait_topic 토픽 초
    local end=$((SECONDS + $2))
    while ((SECONDS < end)); do
        timeout 3s ros2 topic echo --once "$1" >/dev/null 2>&1 && return 0
        sleep 1
    done
    return 1
}
pub_bool() { timeout 5s ros2 topic pub --once "$1" std_msgs/msg/Bool "{data: $2}" >/dev/null 2>&1; }

# ------------------------------------------------------------------ 1. 이미 켜진 정책 노드 확인
if running "pick_place.ros_node"; then
    fail "정책 노드가 이미 실행 중입니다. 그 터미널에서 Ctrl+C로 끈 뒤 다시 실행하세요."
    exit 1
fi
SESSION="$ROOT/field_logs/session_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$SESSION"
say "기록 폴더: ${SESSION#"$ROOT"/}"

# ------------------------------------------------------------------ 2. 카메라
if running "cube_pose_detector|cube_vision.launch.py"; then
    say "카메라가 이미 실행 중이라 그대로 씁니다."
else
    start_bg camera "$SESSION/camera.log" "source '$ROOT/field_setup.bash' vision && exec env -u DISPLAY ros2 launch cube_vision cube_vision.launch.py \
        python_executable:=\"\$(command -v python3)\" \
        config_path:=\"\$PWD/yolo_vision/config/vision.yaml\" \
        model_path:=\"\$PWD/yolo_vision/models/vision_pose_best.pt\" \
        cube_config_path:=\"\$PWD/cube_vision/config/cube_pose.yaml\" \
        calibration_path:=\"\$PWD/cube_vision/config/top_camera_calibration.yaml\""
fi

# ------------------------------------------------------------------ 3. 팔 드라이버
if running "pick_place.arm_driver_load"; then
    say "팔 드라이버가 이미 실행 중이라 그대로 씁니다."
else
    warn "팔 드라이버를 켜고 끌 때 토크가 풀립니다. 팔을 받쳐 주세요."
    start_bg driver "$SESSION/driver.log" "source '$ROOT/field_setup.bash' 01v3 && exec python -m pick_place.arm_driver_load"
fi

cleanup() {
    trap - EXIT INT TERM
    echo
    say "정리합니다."
    if ! $DRY && running "pick_place.ros_node"; then pub_bool /policy_runner/enable false; fi
    if ! $DRY; then
        if ask "토크를 끌까요? 팔을 받친 뒤 y"; then
            pub_bool /safety/torque_enable false && say "토크 해제"
        else
            warn "토크를 켠 채로 둡니다."
        fi
    fi
    stop_bg bag
    stop_bg node
    [[ -n "${TAIL_PID:-}" ]] && kill "$TAIL_PID" 2>/dev/null
    if started driver; then
        if ask "이 스크립트가 켠 팔 드라이버도 끌까요? (토크가 풀립니다. 팔을 받친 뒤 y)"; then stop_bg driver; fi
    fi
    if started camera && ask "이 스크립트가 켠 카메라도 끌까요?"; then stop_bg camera; fi
    summary
    say "기록: ${SESSION#"$ROOT"/}"
    exit 0
}
summary() {
    local log="$SESSION/node.log"
    [[ -f "$log" ]] || return 0
    local ok to other
    ok=$(grep -c "trial finished: success" "$log")
    to=$(grep -c "trial finished: timeout" "$log")
    other=$(grep -c "trial finished: failure\|stopped:" "$log")
    {
        echo "session: ${SESSION##*/}"
        echo "policy: $POLICY"
        echo "dry_run: $DRY"
        echo "success: $ok  timeout: $to  failure/stopped: $other"
        grep -E "trial (started|finished)|stopped|cannot start" "$log" | sed 's/^\[[A-Z]*\] \[[0-9.]*\] \[policy_runner\]: //'
    } > "$SESSION/summary.txt"
    say "결과: 성공 $ok, 시간 초과 $to, 실패·정지 $other (자세한 내용 summary.txt)"
}
trap cleanup EXIT INT TERM

say "카메라와 관절 상태를 기다립니다 (최대 60초)."
wait_topic /vision/cube/pose 60 || { fail "큐브 검출이 들어오지 않습니다. 카메라 로그와 큐브 위치를 확인하세요."; exit 1; }
wait_topic /joint_states 60 || { fail "/joint_states가 들어오지 않습니다. 드라이버 로그와 USB 연결을 확인하세요."; exit 1; }
say "카메라와 관절 상태 확인."

# ------------------------------------------------------------------ 4. 정책 노드
# shellcheck disable=SC2016
POLICY="$(source "$ROOT/field_setup.bash" 01v3 >/dev/null && echo "$policy")"
start_bg node "$SESSION/node.log" "source '$ROOT/field_setup.bash' 01v3 && exec python -m pick_place.ros_node --ros-args \
    --params-file robot_params.yaml -p policy:=\"\$policy\" -p dry_run:=$DRY"
say "정책을 불러옵니다: $POLICY"
for _ in $(seq 120); do
    grep -q "dry_run=" "$SESSION/node.log" 2>/dev/null && break
    started node && ! kill -0 "${STARTED[-1]##*:}" 2>/dev/null && break
    sleep 0.5
done
if ! grep -q "dry_run=" "$SESSION/node.log" 2>/dev/null; then
    fail "정책 노드가 시작되지 않았습니다:"; tail -20 "$SESSION/node.log" >&2; exit 1
fi
grep -o "policy=[^ ]* dry_run=[A-Za-z]*" "$SESSION/node.log" | head -1 | sed 's/^/        /'

# 회차 결과를 화면에 바로 보여 준다
tail -n0 -F "$SESSION/node.log" 2>/dev/null \
    | grep --line-buffered -E "trial (started|finished)|stopped|cannot start|ERROR|control loop paused" \
    | sed -u 's/^\[\([A-Z]*\)\] \[[0-9.]*\] \[policy_runner\]: /    [정책 \1] /' &
TAIL_PID=$!

# ------------------------------------------------------------------ 5. 기록
if $BAG; then
    start_bg bag "$SESSION/bag.log" "exec ros2 bag record -o '$SESSION/bag' \
        /vision/cube/pose /joint_states /joint_targets /policy_runner/status /policy_runner/action /policy_runner/joint_targets_preview"
fi

# ------------------------------------------------------------------ 6. 회차 메뉴
if $DRY; then
    say "미리보기 모드: 팔은 움직이지 않습니다. 회차를 시작하면 /policy_runner/joint_targets_preview에 목표만 나옵니다."
fi
cat <<'EOF'

  r      준비 자세로 이동 (그리퍼 열림)
  Enter  회차 시작          s  회차 정지
  t      토크 켜기          o  토크 끄기 (팔을 받친 뒤)
  q      종료 (정지 → 토크 해제 확인 → 기록 저장)

  위험하면 장비의 비상정지부터 누르세요.
EOF
while true; do
    read -r -p "> " cmd || cleanup
    case "$cmd" in
        "")
            if ! $DRY && ! $TORQUE; then
                warn "토크가 꺼져 있으면 팔이 움직이지 않고 30초 뒤 시간 초과로 끝납니다."
                if ask "팔이 준비 자세이고, 그리퍼가 열렸고, 작업 범위에 손이 없나요? 토크를 켜고 시작합니다"; then
                    pub_bool /safety/torque_enable true && TORQUE=true && say "토크 켜짐" || { fail "토크 명령을 보내지 못했습니다."; continue; }
                else
                    continue
                fi
            fi
            pub_bool /policy_runner/enable true && say "회차 시작 요청 (끝나면 trial finished 줄이 나옵니다)" || fail "시작 요청을 보내지 못했습니다." ;;
        r|R)
            if ! $DRY && ! $TORQUE; then
                warn "토크가 꺼져 있으면 팔이 움직이지 않습니다."
                if ask "작업 범위에 손이 없나요? 토크를 켜고 준비 자세로 옮깁니다"; then
                    pub_bool /safety/torque_enable true && TORQUE=true && say "토크 켜짐" || { fail "토크 명령을 보내지 못했습니다."; continue; }
                else
                    continue
                fi
            fi
            if $DRY; then warn "미리보기 모드에서는 팔을 옮기지 않습니다."; continue; fi
            say "준비 자세로 옮깁니다 (최대 8초)."
            ( source "$ROOT/field_setup.bash" 01v3 >/dev/null && python "$ROOT/ready_pose.py" ) 2>&1 | sed 's/^/    /' ;;
        s|S)
            pub_bool /policy_runner/enable false && say "정지 요청" || fail "정지 요청을 보내지 못했습니다." ;;
        t|T)
            if $DRY; then warn "미리보기 모드에서는 토크를 켜지 않습니다."; continue; fi
            if ask "팔이 준비 자세이고, 그리퍼가 열렸고, 작업 범위에 손이 없나요?"; then
                pub_bool /safety/torque_enable true && TORQUE=true && say "토크 켜짐" || fail "토크 명령을 보내지 못했습니다."
            fi ;;
        o|O)
            if ask "팔을 받쳤나요? 토크를 끕니다"; then
                pub_bool /safety/torque_enable false && TORQUE=false && say "토크 해제" || fail "토크 명령을 보내지 못했습니다."
            fi ;;
        q|Q) cleanup ;;
        *) echo "  r, Enter, s, t, o, q 중 하나" ;;
    esac
done
