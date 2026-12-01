# Pizza Shop Reinforcement Learning

## 1. Project Overview

본 프로젝트는 강화학습을 활용하여 제한된 시간 내에 고객의 주문에 맞는 피자를 제작하고 서빙하는 에이전트를 구현하는 것을 목표로 한다.

Gymnasium 기반의 사용자 정의 Pizza Shop 환경을 구축하고, Q-Learning, DQN, REINFORCE, REINFORCE with Baseline 및 Actor-Critic 알고리즘을 적용하였다.

환경의 복잡도를 Stage 1부터 Stage 3까지 단계적으로 확장하고, 각 알고리즘의 학습 특성에 따른 실험 및 성능 개선을 수행하였다.

## 2. Environment

### 2.1. Environment Configuration

- Gymnasium 기반 사용자 정의 강화학습 환경
- 제한 시간 내 피자 제작 및 서빙
- 전체 주문에 대 FIFO 기반 주문 처리
- 피자 레시피 및 재료 추가 순서 제약 적용
- 매 스텝마다 대기 주문의 남은 시간 감소
- 정확한 서빙에 대한 보상 및 잘못된 행동과 타임아웃에 대한 페널티 적용

### 2.2. Stage Configuration

| 구분 | Stage 1 | Stage 2 | Stage 3 |
|---|---:|---:|---:|
| 피자 메뉴 수 | 2 | 2 | 4 |
| 재료 수 | 3 | 3 | 5 |
| 초기 주문 수 | 2 | 4 | 4 |
| 행동 수 | 5 | 5 | 7 |

- **Stage 1:** 기본 피자 제작 및 주문 처리 학습
- **Stage 2:** 주문 수 증가에 따른 다중 주문 처리 학습
- **Stage 3:** 메뉴 및 재료 확장에 따른 복잡한 주문 처리 학습

### 2.3. Pizza Menu

| Menu | Ingredients | Stage |
|---|---|---|
| Cheese | Dough, Cheese | 1, 2, 3 |
| Pepperoni | Dough, Cheese, Pepperoni | 1, 2, 3 |
| Mushroom | Dough, Cheese, Mushroom | 3 |
| Special | Dough, Cheese, Pepperoni, Mushroom, Olive | 3 |

### 2.4. Action Space

| Action | Description |
|---|---|
| Idle | 대기 |
| Add Dough | 도우 추가 |
| Add Cheese | 치즈 추가 |
| Add Pepperoni | 페퍼로니 추가 |
| Add Mushroom | 머쉬룸 추가 (Stage 3) |
| Add Olive | 올리브 추가 (Stage 3) |
| Serve | 피자 서빙 |

## 3. Algorithms

| Algorithm | Description |
|---|---|
| Q-Learning | Q-Table을 활용하여 상태별 행동 가치를 학습하는 강화학습 알고리즘 |
| DQN | 신경망을 활용하여 행동 가치 함수를 근사하는 강화학습 알고리즘 |
| REINFORCE | Monte Carlo Return 기반으로 정책을 직접 학습하는 Policy Gradient 알고리즘 |
| REINFORCE with Baseline | 상태 가치 기반 Baseline을 활용하여 정책 경사 추정의 분산을 감소시키는 알고리즘 |
| Actor-Critic | Actor와 Critic을 결합하여 TD Learning 기반으로 정책 및 가치 함수를 학습하는 알고리즘 |

## 4. Repository Structure

`main` 브랜치에는 각 알고리즘의 Stage별 최종 모델 코드를 포함하고 있다.

| Algorithm | Stage | File |
|---|---:|---|
| Q-Learning | 1 | `q_learning_lab.ipynb` |
| Q-Learning | 2 | `q_learning_2_lab.ipynb` |
| Q-Learning | 3 | `q_learning_3_lab.ipynb` |
| DQN | 1 | `dqn1_project_final.ipynb` |
| DQN | 2 | `dqn2_project_final.ipynb` |
| DQN | 3 | `dqn3_project_final.ipynb` |
| REINFORCE with Baseline | 1 | `stage1_reinforce_with_baseline_final.ipynb` |
| REINFORCE with Baseline | 2 | `stage2_reinforce_with_baseline_final.ipynb` |
| Actor-Critic | 3 | `stage3_actor_critic_final.ipynb` |

## 5. Branch Guide

알고리즘별 세부 구현 방식, 단계별 실험 과정, 환경 구현 코드, 하이퍼파라미터 설정 및 학습 결과 분석은 각 알고리즘의 브랜치와 해당 브랜치의 README를 참고한다.

| Branch | Description |
|---|---|
| Q-Learning | Q-Learning 구현 및 단계별 실험 |
| DQN | DQN 구현 및 단계별 실험 |
| REINFORCE | REINFORCE 및 REINFORCE with Baseline 구현, 단계별 실험 및 재현성 검증 |
| Actor-Critic | Actor-Critic 구현, 단계별 실험, 메뉴별 성능 평가 및 재현성 검증 |

## 6. Final Results

### 6.1. Order Completion Rate

| Algorithm | Stage 1 | Stage 2 | Stage 3 |
|---|---:|---:|---:|
| Q-Learning | 81.40% | 81.85% | 82.42% |
| DQN | 89.60% | 91.05% | 95.40% |
| REINFORCE with Baseline | 100.00% | 99.75% | - |
| Actor-Critic | - | - | 97.00% |

※ Q-Learning 및 DQN은 최종 모델의 별도 평가 결과 기준

※ REINFORCE with Baseline 및 Actor-Critic은 Seed 42의 마지막 100에피소드 학습 결과 기준

### 6.2. Final Order Timer Configuration

| Algorithm | Stage 1 | Stage 2 | Stage 3 |
|---|---:|---:|---:|
| Q-Learning | 6~8 | 8~18 | 12~22 |
| DQN | 6~10 | 10~20 | 14~28 |
| REINFORCE with Baseline | 8~12 | 16~24 | - |
| Actor-Critic | - | - | 36~48 |

※ 주문별 초기 제한 시간이며, 단위는 Step이다.

각 알고리즘의 학습 특성에 따라 주문 타이머, 보상 구조, 학습 조건 등을 조정하여 최종 모델을 선정하였다.

## 7. Requirements & Usage

### 7.1. Requirements

- Python
- Jupyter Notebook / Google Colab
- Gymnasium
- NumPy
- PyTorch
- Pandas
- Matplotlib
- Seaborn
- tqdm

### 7.2. Installation

```bash
pip install gymnasium numpy torch pandas matplotlib seaborn tqdm
```

### 7.3. Usage

1. GitHub Repository에서 실행할 알고리즘 및 Stage의 최종 모델 노트북을 다운로드한다.
2. Jupyter Notebook 또는 Google Colab에서 노트북을 실행한다.
3. 필요한 라이브러리와 환경 코드를 준비하고 실행 경로를 설정한다.
4. 환경 초기화, 모델 학습 및 성능 평가를 순차적으로 수행한다.
5. 학습 결과와 에이전트의 주문 처리 과정을 확인한다.

알고리즘별 추가 환경 코드 및 세부 실행 방법은 해당 브랜치를 참고한다.

## 8. Limitations & Further Development

### 8.1. Limitations

- Strict Global FIFO 방식에 따른 주문 처리 병목 현상
- 선두 주문의 처리 지연으로 인한 후속 주문의 타임아웃 발생 가능성
- 메뉴 및 재료 증가에 따른 상태·행동 공간 확장과 학습 난이도 증가
- 알고리즘별 실험 조건 및 평가 방식 차이에 따른 직접적인 성능 비교의 한계

### 8.2. Further Development

- EDF(Earliest Deadline First) 기반 Dynamic Task Scheduling 도입
- 남은 시간 및 필요 조리 스텝을 고려한 동적 주문 우선순위 적용
- 대기열 내 동일 메뉴 주문에 대한 대체 서빙 허용
- 불필요한 행동 감소 및 주문 처리 효율 개선
- 실시간 주문 추가 등 실제 피자 매장과 유사한 환경으로 확장

이를 통해 주문 처리 병목 현상을 완화하고, 전체 주문 완수율 및 자원 활용 효율을 향상시키는 것을 목표로 한다.

## 9. Conclusion

본 프로젝트에서는 Pizza Shop 환경에 다양한 강화학습 알고리즘을 적용하고, 단계별 환경 확장에 따른 학습 성능 및 알고리즘별 특성을 분석하였다.

보상 구조, 주문 제한 시간, 하이퍼파라미터 및 학습 방식에 대한 다양한 실험을 통해 각 Stage의 학습 성능을 개선하였으며, 최종적으로 모든 Stage의 최종 모델에서 80% 이상의 주문 성공률을 달성하였다.

알고리즘별 세부 실험 과정과 학습 결과는 각 브랜치에서 확인할 수 있다.
