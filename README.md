# pizza_env & Q-Learning Agent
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

q_learning_2

q_learning_3


