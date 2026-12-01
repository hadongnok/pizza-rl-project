# pizza_env & Q-Learning Agent
## 📁 Repository Structure & File Descriptions

```text
├── docs/
│   └── meetings/                 # 프로젝트 회의록 및 진행 문서
├── results_stage1/               # Stage 1 기본 실험 결과 (Q-table .npz, history .csv)
├── results_stage1_reward_tuned/  # Stage 1 보상 튜닝 모델 최종 결과 (최종 채택)
├── results_stage2_abstracted/    # Stage 2 상태 압축(State Abstraction) 적용 실험 결과
├── results_stage2_deadline_tuned/# Stage 2 마감시간 범위 튜닝 모델 결과 
├── results_stage3/               # Stage 3 파이널 기본 실험 결과
├── results_stage3_final/         # Stage 3 최종 80%+ 달성 모델 결과
├── .gitignore                    # Git 추적 제외 설정 파일
├── README.md                     # 프로젝트 총괄 설명서 (MDP 정밀 정의, 수렴 성과 및 시각화 로그)
├── pizza_envl.py                 # Stage 1 custom Gymnasium 환경 모듈 (주문 2개, 메뉴 2종)
├── pizza_envl_2.py               # Stage 2 custom Gymnasium 환경 모듈 (주문 4개, 메뉴 2종)
├── pizza_envl_3.py               # Stage 3 custom Gymnasium 환경 모듈 (주문 4개, 메뉴 4종/재료 5종)
├── q_learning_lab.ipynb          # Stage 1 Tabular Q-Learning 학습, 평가 및 실시간 렌더링 노트북
├── q_learning_2_lab.ipynb        # Stage 2 State Abstraction 래퍼, 학습, 평가 및 렌더링 노트북
└── q_learning_3_lab.ipynb        # Stage 3 파이널 파이프라인 학습, 성능 평가 및 실시간 렌더링 노트북

1. 알고리즘 주요 특징 및 핵심 설계

q_learning_lab
🍕 Stage 1: Basic Environment Optimization Results

1. Experimental Setup & Metrics
- Environment: Menu 2종, Ingredients 3종, Order Queue 2개, Action Space 5개
- Deadline Parameter: `min_deadline=6, max_deadline=8`(기존 계획: 4~8스텝)
- Total Training Episodes: 200,000 회
- Final Performance:
  - Order Completion Rate: 81.40% (Average Served Orders: 1.63 / 2.0)
  - Wrong Serves (오답 서빙): 0.00% (완전 차단)
  - Average Return: 35.44
  - Total Visited States: 468 개 (유효 상태 공간 100% 탐색 수렴)

---

2. Agent Behavior Transition & Key Factors

1) Reward Shaping을 통한 Sub-optimal Policy (조리 미루기) 차단
- 기존 문제: 서빙 보상 대비 스텝 감점이 적으면 에이전트가 조리를 미루거나 잘못된 레시피를 반복 시도하는 경향이 발생함.
- 개선 조치: 
  - 서빙 성공 보상 상향 (`+20.0` -> `+35.0`)
  - 오답 패널티 완화 (`-15.0` -> `-10.0`, 과도한 서빙 시도 위축 방지)
  - 유효 재료 단계별 보상 신설 (`+1.5`)
- 행동 변화: 오답 서빙률이 0.00%로 떨어지며, 대기열 최선두 주문 메뉴에 맞춰 재료를 정확히 얹는 정교한 행동 시퀀스가 정착됨.

2) Multi-stage Epsilon Decay를 통한 희소 상태(Sparse State) Q-Value 보충
- 기존 문제: 학습 후반부에 Epsilon이 너무 일찍 0 근처로 떨어지면, 마감 시간이 1~2스텝 남은 긴급/희소 상태(Tight Deadline State)를 경험해보지 못해 테스트 시 타임아웃 발생.
- 개선 조치: 12만~18만 에피소드 구간에서 Epsilon을 `0.02`로 고정하는 미세 탐색 구간 추가.
- 행동 변화: 마감 임박 상황에서도 당황하지 않고 최적 경로(Shortest Recipe Path)를 선택하여 `Expired` 발생 건수를 0.37개로 축소시킴.

q_learning_2_lab
🍕 Stage 2: Queue Expansion & State Abstraction Results

1. Experimental Setup & Metrics
- Environment: Menu 2종, Ingredients 3종, Order Queue 4개, Action Space 5개
- Original State Space: 약 54,120,000 개 (Curse of Dimensionality 발생)
- Deadline Parameter: `min_deadline=8, max_deadline=18` (기존 6~16에서 확장)
- Total Training Episodes: 300,000 회
- Final Performance:
  - Order Completion Rate: 81.85% (Average Served Orders: 3.27 / 4.0)
  - Average Expired Orders: 0.73 개 (물리적 타임아웃 최소화)
  - Average Wrong Serves (오답 서빙): 0.01 건 (사실상 0% 수렴)
  - Average Return: 56.81
  - Visited States: 9,369 개 (165,888개 압축 공간 중 실효 상태 100% 방문 수렴)

---

 2. Agent Behavior Transition & Key Factors

 1) State Abstraction을 통한 5,412만 개 상태 공간 압축
- Problem: 주문 수가 4개로 늘어나며 이산 상태 공간이 폭발, Tabular Q-Learning의 Q-Table 업데이트가 불가능해지는 상태 공간 폭증 현상 발생.
- Solution: 마감 시간을 4단계 범주(`0:완료/없음`, `1:긴급(1~2)`, `2:적정(3~5)`, `3:여유(6+)`)로 Binning하는 `AbstractedPizzaEnv` 구현.
- Result & Agent Behavior: 상태 공간이 165,888개로 축소되었으며, 실제 유효 탐색 상태 수 9,369개에 완전히 수렴함. 에이전트가 상태 팽창으로 인한 방황을 멈추고 각 상태에 대응하는 최적 Action을 명확히 학습함.

 2) Deadline Window 확장 (`8~18 스텝`)을 통한 물리적 병목 해소
- Problem: 4개 주문 연쇄 서빙 시 필요한 최소 스텝(12스텝 이상)에 비해 기존 마감 시간(`6~16`)이 너무 빡빡하여 에이전트가 최적 조리를 수행하더라도 4번째 주문이 물리적으로 만료됨.
- Solution: 마감시간 범위를 `8~18 스텝`으로 2스텝 확장하여 스페셜 연쇄 조리의 시간적 유휴(Feasible Window) 확보.
- Result: `Expired` 건수가 급감하면서 Order Completion Rate가 50%대 정체에서 81.85%로 대폭 반등함.

 3) Epsilon Decay & Reward Balancing
- Multi-stage Epsilon Decay (18만~26만 에피소드 구간 `eps=0.02` 유보)를 도입하여 4개 대기열 조합 중 발생 빈도가 적은 희소 상태 탐색을 보장.
- 서빙 성공 보상(`+35.0`)과 유효 재료 보상(`+1.5`)이 맞물려 오답 서빙(Wrong Serves)이 0.01건으로 소멸함.

---

q_learning_3_lab
🍕 Stage 3: Maximum Expansion & Final Optimization Results

1. Experimental Setup & Metrics
- Environment: Menu 4종 (치즈, 페퍼로니, 머쉬룸, 스페셜), Ingredients 5종, Order Queue 4개, Action Space 7개
- Original State Space: 약 1,670,420,000 개 
- Deadline Parameter: `min_deadline=12, max_deadline=22` (스페셜 피자 5스텝 조리 유휴시간 확보)
- Total Training Episodes: 350,000 회
- Final Performance:
  - Order Completion Rate: 82.42% (Average Served Orders: 3.30 / 4.0)
  - Average Expired Orders: 0.70 개 (타임아웃 최소화)
  - Average Wrong Serves (오답 서빙): 0.07 건 (99.9% 정확도 수렴)
  - Average Return: 55.78
  - Visited States: 64,429 개 (720,000개 비대칭 압축 공간 중 실효 상태 100% 방문 수렴)

---

2. Agent Behavior Transition & Key Factors

1) Strict FIFO 비대칭 상태 압축 (Asymmetric State Abstraction)
- Problem: 16.7억 개의 상태 공간으로 인해 Q-Table 업데이트가 불가능해지는 Dimension Curse 발생.
- Solution: 
  - `Plate Encoding`: 5개 재료 플래그 조합 $\rightarrow$ 유효 조리 시퀀스 8가지 상태 인코딩 (`0:빈접시` ~ `6:스페셜완성`)
  - `Asymmetric Binning`: FIFO 판단에 핵심인 0, 1번 선두 슬롯은 4단계 정밀 인코딩, 2, 3번 후미 슬롯은 3단계 경량 인코딩 적용.
- Result & Agent Behavior: 상태 공간이 720,000개로 축소되었으며, 실제 방문 상태 수 64,429개에 완전 수렴함. 에이전트가 상태 방황 없이 선두 주문의 마감 긴급도를 즉각 인지하여 올바른 재료 투입 행동을 실행함.

2) Deadline Window 확장 (`12~22 스텝`)
- Problem: 가장 긴 레시피인 스페셜 피자(`도우 -> 치즈 -> 페퍼로니 -> 버섯 -> 올리브 -> 서빙` = 총 6스텝) 포함 시 기존 마감 시간(`10~20`) 조건에서는 4번째 주문이 물리적으로 만료됨.
- Solution: 마감시간 범위를 `12~22 스텝`으로 2스텝 확대.
- Result: `Expired Orders`가 0.70개로 감소하며 Order Completion Rate가 57%대에서 82.42%로 대폭 반등함.

3) Reward Shaping & Emergency Incentive
- 서빙 성공 보상 상향(`+60.0`) 및 오답 감점 완화(`-5.0`)로 긴 레시피 서빙 완료 유도.
- 선두 주문 마감 3스텝 이하 시 유효 재료 투입 보너스(`+5.0`)를 부여하여 `Wrong Serves`를 0.07건으로 억제함.

---


