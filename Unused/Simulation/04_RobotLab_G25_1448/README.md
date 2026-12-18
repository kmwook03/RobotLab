# 04 · G25-1448 · MuJoCo 평가와 추가 학습

수평 운반과 하강 경로를 비교한다. 03과 비교하면 수평 편차는 작지만 첫 파지 성공은 적다. 독립 시험에서 697/736회(94.70%) 완주했고 531회는 재시도 없이 성공했다.

## 1. WSL 환경

03~05가 포함된 저장소에서 시작한다. 01의 장면, 02의 환경과 공통 [robust](../robust/README.md) 코드, 같은 번호의 Model과 Doc을 함께 사용한다.

```bash
cd ~/src/RobotLab/Simulation/04_RobotLab_G25_1448
python3 -m venv .bootstrap
.bootstrap/bin/python -m pip install uv
.bootstrap/bin/uv python install 3.11
.bootstrap/bin/uv venv --python 3.11 --seed .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## 2. 저장된 정책 확인

```bash
python run.py basic  # 시드 0~9와 재시도 집계
python run.py normal  # 일반 무작위 320회
python run.py combined  # 복합 320회
python run.py stress  # 고난도 96회
```

실행마다 `outputs/날짜_시간/evaluation.json`에 회차별 결과와 집계를 저장한다. 빠른 확인은 `python run.py combined --trials 10`으로 한다.

## 3. 추가 학습

```bash
python run.py train --generations 1 --workers 3  # 배포 정책에서 한 세대만 탐색해 설치 확인
python run.py train --generations 20 --workers 3  # 새 실험에서 20세대 탐색
```

각 명령은 배포 ZIP에서 새로 시작한다. 한 세대에 13개 후보를 12개 배치에서 비교하고 기본 시드 전승 후보에 추가 40회 짝비교를 적용한다. `search.jsonl`의 `adopt`가 참이면 `G25/g번호.zip`이 해당 실행의 출력 폴더에 생긴다. 채택된 후보가 없으면 기존 정책을 유지한다. 아래는 채택된 파일이 있을 때만 실행한다.

```bash
read -r -p '새 ZIP의 WSL 경로 ' candidate
python run.py basic --policy "$candidate"  # 추가 학습 결과의 기본 동작 확인
```

새 후보를 고를 때 최종 시험 시드를 반복 사용하면 독립 평가로 해석할 수 없다. 원본의 장시간 자동 탐색 전체를 재현하는 명령은 아니다.

영상 경로는 `Doc/04_RobotLab_G25_1448/recording/simulation.mp4`이다.

[배포](../../Model/04_RobotLab_G25_1448/README.md) · [추가 학습](../../Simulation/04_RobotLab_G25_1448/README.md) · [평가 기록](../../Doc/04_RobotLab_G25_1448/README.md)
