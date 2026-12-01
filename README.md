# Actor-Critic

## 1. Overview

본 프로젝트에서는 강화학습 기반 Pizza Shop 환경에서 Actor-Critic 알고리즘을 활용하여 에이전트가 제한된 시간 내에 주문에 맞는 피자를 제작하고 서빙하도록 학습하였다.

기존 REINFORCE with Baseline 알고리즘은 Stage 1 및 Stage 2에서 높은 주문 성공률을 달성하였으나, Stage 3에서는 메뉴와 재료의 증가에 따른 상태 및 행동 공간 확장으로 학습 성능이 저하되었다.

이를 개선하기 위해 TD Learning 기반의 Actor-Critic 알고리즘을 도입하고, Entropy Bonus, Reward Shaping 및 학습 에피소드 수 조정을 통해 학습 성능을 개선하였다.

## 2. Repository Structure

| File | Description |
|---|---|
| `03_1_actor_critic.ipynb` | Actor-Critic 알고리즘 구현 및 단계별 실험 |
| `03_2_stage3_actor_critic_seed_validation.ipynb` | Stage 3 학습 성능 재현성 검증 및 엔트로피 보너스 계수 비교 |
| `pizza_shop_env_3.py` | Stage 3 환경 구현 코드 |
| `stage3_actor_critic_final.ipynb` | Stage 3 최종 모델 및 텍스트 기반 렌더링 |

### Final Model

- **Stage 3:** `stage3_actor_critic_final.ipynb`

최종 모델 노트북에는 환경 구현, 모델 학습, 학습 결과 분석 및 텍스트 기반 렌더링 코드가 포함되어 있다. 세부 실험 과정, 메뉴별 성능 평가 및 재현성 검증 결과는 별도의 실험 노트북에서 확인할 수 있다.

## 3. Algorithm

### Actor-Critic

- Policy Gradient와 Value Function을 결합한 강화학습 알고리즘
- Actor를 통해 상태에 따른 행동 선택 확률 학습
- Critic을 통해 현재 상태의 가치 추정
- TD Target과 예측 상태 가치의 차이인 TD Error를 활용하여 정책 업데이트
- 에피소드 종료 이전에도 모델 업데이트 가능

### Network Architecture

Actor와 Critic이 은닉층을 공유하는 Shared Network 구조를 적용하였다.

| Layer | Configuration |
|---|---|
| Input Layer | 13 |
| Shared Hidden Layer | 256 |
| Activation Function | ReLU |
| Actor Output | 7 (Softmax) |
| Critic Output | 1 (Linear) |

### Learning Improvements

- **Entropy Bonus:** 행동 선택의 다양성을 유지하여 탐색 촉진
- **Reward Shaping:** 올바른 재료 추가 및 피자 제작 완료에 대한 중간 보상 제공
- **Training Episodes:** 학습 에피소드 수를 확장하여 충분한 학습 기회 확보

## 4. Environment

| 구분 | Stage 3 |
|---|---:|
| 피자 메뉴 수 | 4 |
| 재료 수 | 5 |
| 초기 주문 수 | 4 |
| State Dimension | 13 |
| Action Dimension | 7 |
| 주문 타이머 | 36~48 |
| Maximum Steps | 100 |

- Gymnasium 기반 사용자 정의 강화학습 환경
- Strict Global FIFO 기반 주문 처리
- 재료 추가 순서 및 피자 레시피 제약 적용
- 매 스텝마다 모든 대기 주문의 타이머 감소
- 모든 주문이 처리되거나 만료되면 에피소드 종료

### Pizza Menu

| Menu | Ingredients |
|---|---|
| Cheese | Dough, Cheese |
| Pepperoni | Dough, Cheese, Pepperoni |
| Mushroom | Dough, Cheese, Mushroom |
| Special | Dough, Cheese, Pepperoni, Mushroom, Olive |

### Action Space

| Action ID | Action |
|---:|---|
| 0 | Idle |
| 1 | Add Dough |
| 2 | Add Cheese |
| 3 | Add Pepperoni |
| 4 | Add Mushroom |
| 5 | Add Olive |
| 6 | Serve |

### Reward Structure

| Condition | Reward |
|---|---:|
| 정확한 피자 서빙 | +150 |
| 올바른 다음 재료 추가 | +5 |
| 올바른 마지막 재료 추가 및 피자 제작 완료 | +10 |
| 잘못된 피자 서빙 | -15 |
| 재료 중복 추가 및 선행 조건 위반 | -2 |
| 주문 타임아웃 | -50 |
| 기본 스텝 비용 | -0.1 |

※ Actor-Critic 최종 모델 기준이며, 피자 제작 완료 시 +5 대신 +10의 Shaping Reward를 적용한다.

## 5. Experimental Process

| 실험 | 주요 실험 조건 | 주문 성공률 |
|---|---|---:|
| Experiment 1 | 기본 Actor-Critic 적용 | 0.00% |
| Experiment 2 | Entropy Bonus 도입 (0.01) | 0.00% |
| Experiment 3 | 올바른 재료 추가 보상 도입 (+5) | 47.75% |
| Experiment 4 | 피자 제작 완료 보상 도입 (+10) | 51.25% |
| Experiment 5 | 엔트로피 보너스 계수 증가 (0.05) | 57.25% |
| Experiment 6 | 학습 에피소드 수 확장 (4,000) | 97.00% |

※ Seed 42 기준 마지막 100에피소드의 주문 성공률

기본 Actor-Critic 알고리즘 및 Entropy Bonus 도입만으로는 유의미한 학습 성능 개선이 나타나지 않았다.

Reward Shaping을 적용하여 올바른 재료 추가 및 피자 제작 과정에 대한 중간 보상을 제공한 이후 주문 성공률이 향상되었다.

이후 엔트로피 보너스 계수를 증가시키고 학습 에피소드 수를 확장하여 Stage 3에서 높은 주문 성공률을 달성하였다.

## 6. Hyperparameters

| Parameter | Value |
|---|---|
| Training Episodes | 4,000 |
| Learning Rate | 0.0002 |
| Discount Factor (γ) | 0.98 |
| Optimizer | Adam |
| Shared Hidden Layer | 256 |
| Activation Function | ReLU |
| Actor Output | Softmax |
| Critic Loss | Smooth L1 Loss |
| Rollout Length | 10 |
| TD Target | 1-step TD |
| Reward Scale | 100 |
| Entropy Coefficient | 0.05 |
| Shaping Reward | 5 |
| Completion Shaping Reward | 10 |
| Training Device | CPU |
| Random Seeds | 42, 123, 2026 |

※ Actor-Critic Experiment 6 최종 모델 기준

## 7. Final Results

### 7.1. Stage 3 Training Results

| Seed | Average Reward | Success Rate | Timeout Rate |
|---|---:|---:|---:|
| 42 | 638.67 | 97.00% | 3.00% |
| 123 | 633.85 | 96.50% | 3.50% |
| 2026 | 629.66 | 96.00% | 4.00% |
| **Mean** | **634.06** | **96.50%** | **3.50%** |

※ 각 시드별 마지막 100에피소드 기준

### 7.2. Menu-specific Evaluation

최종 학습된 모델을 대상으로 동일한 평가 시드(42)를 적용하여 100에피소드, 총 400개 주문에 대한 별도 성능 평가를 수행하였다.

| Training Seed | Cheese | Pepperoni | Mushroom | Special | Total |
|---|---:|---:|---:|---:|---:|
| 42 | 96.77% | 93.94% | 89.22% | 96.23% | 94.00% |
| 123 | 96.77% | 95.96% | 92.16% | 96.23% | 95.25% |
| 2026 | 97.85% | 91.92% | 93.14% | 94.34% | 94.25% |
| **Mean** | **97.13%** | **93.94%** | **91.51%** | **95.60%** | **94.50%** |

세 가지 랜덤 시드에서 모든 메뉴에 대해 높은 주문 성공률을 기록하였으며, 가장 많은 재료를 요구하는 Special Pizza에서도 평균 95.60%의 주문 성공률을 달성하였다.

## 8. Seed Validation & Final Model Selection

엔트로피 보너스 계수에 따른 학습 성능 차이를 확인하기 위해 동일한 환경 및 학습 조건에서 엔트로피 보너스 계수 0.01과 0.05를 비교하였다.

각 조건에 대해 세 가지 랜덤 시드(42, 123, 2026)를 적용하여 4,000에피소드의 학습을 수행하였다.

### Entropy Coefficient: 0.01

| Seed | Training Success Rate | Evaluation Success Rate |
|---|---:|---:|
| 42 | 59.25% | 48.50% |
| 123 | 49.50% | 49.50% |
| 2026 | 56.75% | 47.25% |
| **Mean** | **55.17%** | **48.42%** |

### Entropy Coefficient: 0.05

| Seed | Training Success Rate | Evaluation Success Rate |
|---|---:|---:|
| 42 | 97.00% | 94.00% |
| 123 | 96.50% | 95.25% |
| 2026 | 96.00% | 94.25% |
| **Mean** | **96.50%** | **94.50%** |

### Performance Comparison

| Metric | Entropy 0.01 | Entropy 0.05 |
|---|---:|---:|
| Training Success Rate | 55.17 ± 5.06% | 96.50 ± 0.50% |
| Average Reward | 259.55 ± 38.12 | 634.06 ± 4.51 |
| Evaluation Success Rate | 48.42 ± 1.13% | 94.50 ± 0.66% |
| Special Pizza Success Rate | 0.00 ± 0.00% | 95.60 ± 1.09% |
| Idle Action Ratio | 33.36 ± 13.22% | 3.67 ± 0.26% |
| Add Olive Action Ratio | 0.04 ± 0.04% | 6.84 ± 0.56% |

※ 세 가지 랜덤 시드에 대한 평균 및 표본 표준편차 기준

엔트로피 보너스 계수 0.05를 적용한 모델은 0.01을 적용한 모델보다 높은 주문 성공률과 낮은 성능 편차를 기록하였다.

특히 Idle 행동 비율이 감소하고 Add Olive 행동 비율이 증가하였으며, 엔트로피 보너스 계수 0.01에서 학습하지 못했던 Special Pizza 제작 및 서빙에도 성공하였다.

따라서 동일한 실험 환경 및 평가 조건에서 엔트로피 보너스 계수 0.05의 학습 성능에 대한 재현성과 안정성을 확인하였으며, **엔트로피 보너스 계수 0.05를 적용한 Actor-Critic Experiment 6을 Stage 3 최종 모델로 선정하였다.**

## 9. Text-based Rendering

최종 학습된 모델을 활용하여 단일 에피소드의 실행 과정을 텍스트 기반 렌더링으로 시연하였다.

- 스텝별 에이전트 행동
- 현재 조리대의 재료 상태
- FIFO 주문 목록 및 남은 타이머
- 행동별 보상 및 누적 보상
- 주문 성공 및 타임아웃 여부

### Execution Result

| Metric | Result |
|---|---:|
| Total Steps | 23 |
| Total Reward | 666.70 |
| Total Orders | 4 |
| Successful Orders | 4 |
| Timed-out Orders | 0 |
| Remaining Orders | 0 |
| Success Rate | 100.00% |
| Timeout Rate | 0.00% |

※ Seed 42 기반 단일 에피소드 실행 결과

FIFO 방식에 따라 치즈 피자 2개, 머쉬룸 피자 1개, 페퍼로니 피자 1개를 순차적으로 제작 및 서빙하였다.

일부 재료 중복 추가 및 잘못된 서빙이 발생하였으나, 재제작을 통해 제한된 시간 내에 모든 주문을 성공적으로 처리하였다.

## 10. Limitations & Further Development

Actor-Critic 알고리즘을 적용하여 Stage 3에서 높은 주문 성공률을 달성하였으나, 일부 불필요한 행동 및 잘못된 서빙이 발생하는 한계가 존재한다.

또한 Strict Global FIFO 방식에서는 선두 주문의 처리 지연으로 인해 후속 주문의 타임아웃이 발생할 가능성이 존재한다.

향후 다음과 같은 개선 방안을 고려할 수 있다.

- 불필요한 행동 감소 및 주문 처리 스텝 최적화
- 하이퍼파라미터 및 보상 구조 추가 최적화
- EDF(Earliest Deadline First) 기반 Dynamic Task Scheduling 도입
- 남은 시간과 필요 조리 스텝을 고려한 동적 주문 우선순위 적용
- 실시간 주문 추가 등 실제 피자 매장과 유사한 환경으로 확장

## 11. Requirements

- Python
- Gymnasium
- PyTorch
- NumPy
- Matplotlib

```bash
pip install gymnasium torch numpy matplotlib
```

## 12. Conclusion

REINFORCE with Baseline 알고리즘의 Stage 3 학습 한계를 개선하기 위해 TD Learning 기반의 Actor-Critic 알고리즘을 도입하였다.

Entropy Bonus, Reward Shaping 및 학습 에피소드 수 확장을 통해 단계적으로 학습 성능을 개선하였다.

최종적으로 세 가지 랜덤 시드에서 평균 96.50%의 학습 후반 주문 성공률과 평균 94.50%의 별도 평가 주문 성공률을 달성하였다.

또한 엔트로피 보너스 계수 비교 실험을 통해 학습 성능의 재현성과 안정성을 확인하였으며, 엔트로피 보너스 계수 0.05를 적용한 Actor-Critic Experiment 6을 Stage 3 최종 모델로 선정하였다.
