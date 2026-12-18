# Bash에서 source ~/RobotLab/field_setup.bash <단계> 로 사용한다. 최종 모델은 01v3 (v3_ft). 이전 모델은 Unused/에 있다.
# 환경과 작업 폴더만 선택한다. 설치, 빌드, 장비 구동은 하지 않는다.
_robotlab_setup() {
    local mode="$1" root work file
    local -a files
    shift
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || return 1
    ROS_SETUP="${ROS_SETUP:-$HOME/ros2_base/install/setup.bash}"
    if [[ ! -f "$ROS_SETUP" && "$ROS_SETUP" == "$HOME/ros2_base/install/setup.bash" ]]; then
        [[ ! -f "$HOME/ros_base/install/setup.bash" ]] || ROS_SETUP="$HOME/ros_base/install/setup.bash"
    fi
    export ROS_SETUP
    files=("$ROS_SETUP")
    work="$root"
    case "$mode" in
        base) ;;
        python|yolo|vision|check|01v3) files+=("$root/.venv/bin/activate") ;;
        *) echo '사용법: source ~/RobotLab/field_setup.bash base|python|yolo|vision|check|01v3' >&2; return 2 ;;
    esac
    case "$mode" in
        yolo|vision) work="$root/yolo" ;;
        01v3) work="$root/Simulation/01v3_RobotLab_PPO" ;;
    esac
    case "$mode" in
        check|01v3) files+=("$root/driver/install/local_setup.bash") ;;
    esac
    case "$mode" in
        check|vision) files+=("$root/yolo/install/local_setup.bash") ;;
    esac
    for file in "${files[@]}"; do
        if [[ ! -r "$file" ]]; then
            echo "파일을 찾을 수 없습니다. ONESHOT 1~2절 확인: $file" >&2
            return 1
        fi
    done
    unset policy
    case "$mode" in
        01v3) policy=../../Model/01v3_RobotLab_PPO/policies/v3_ft_policy_final.zip ;;
    esac
    if [[ -n "${policy:-}" ]] && [[ ! -s "$work/$policy" || ! -s "$work/robot_params.yaml" ]]; then
        echo "정책 또는 robot_params.yaml 누락: $work (ONESHOT 2절)" >&2
        return 1
    fi
    for file in "${files[@]}"; do
        source "$file" || return 1
    done
    command -v ros2 >/dev/null || { echo "ros2 없음: $ROS_SETUP" >&2; return 1; }
    export ROS_DOMAIN_ID="${ROBOTLAB_DOMAIN_ID:-13}" ROS_LOCALHOST_ONLY=0
    export RMW_IMPLEMENTATION=rmw_fastrtps_cpp PYTHONDONTWRITEBYTECODE=1
    cd "$work" || return 1
}
_robotlab_setup "${1:-}"
