# REINFORCE & REINFORCE with Baseline

## 1. Overview

본 프로젝트에서는 강화학습 기반 Pizza Shop 환경에서 REINFORCE 알고리즘을 활용하여 에이전트가 제한된 시간 내에 주문에 맞는 피자를 제작하고 서빙하도록 학습하였다.

기본 REINFORCE 알고리즘의 학습 한계를 확인하고, 상태 가치를 추정하는 Value Network를 추가한 REINFORCE with Baseline 알고리즘을 적용하여 학습 성능을 개선하였다.

## Repository Structure

| File | Description |
|---|---|
| `01_reinforce.ipynb` | 기본 REINFORCE 알고리즘 구현 및 실험 |
| `02_1_reinforce_with_baseline.ipynb` | REINFORCE with Baseline 구현 및 단계별 실험 |
| `02_2_stage1_reinforce_with_baseline_seed_validation.ipynb` | Stage 1 학습 성능 재현성 검증 |
| `02_2_stage2_reinforce_with_baseline_seed_validation.ipynb` | Stage 2 학습 성능 재현성 검증 |
| `pizza_shop_env_1.py` | Stage 1 환경 구현 코드 |
| `pizza_shop_env_2.py` | Stage 2 환경 구현 코드 |
| `stage1_reinforce_with_baseline_final.ipynb` | Stage 1 최종 모델 및 텍스트 기반 렌더링 |
| `stage2_reinforce_with_baseline_final.ipynb` | Stage 2 최종 모델 및 텍스트 기반 렌더링 |

### Final Models

- **Stage 1:** `stage1_reinforce_with_baseline_final.ipynb`
- **Stage 2:** `stage2_reinforce_with_baseline_final.ipynb`

각 최종 모델 노트북에는 환경 구현, 모델 학습, 학습 결과 분석 및 텍스트 기반 렌더링 코드가 포함되어 있다.

## 2. Algorithm

### REINFORCE

- Policy Gradient 기반 강화학습 알고리즘
- Policy Network를 통해 행동 선택 확률을 직접 학습
- Monte Carlo Return을 활용하여 누적 보상 계산
- 에피소드 종료 후 정책 업데이트 수행

### REINFORCE with Baseline

- 기존 Policy Network에 Value Network 추가
- 실제 Return과 예측 상태 가치의 차이인 Advantage를 활용하여 정책 업데이트
- Baseline을 통한 정책 경사 추정의 분산 감소 및 학습 안정성 개선

## 3. Environment

| 구분 | Stage 1 | Stage 2 | Stage 3 |
|---|---:|---:|---:|
| 피자 메뉴 수 | 2 | 2 | 4 |
| 재료 수 | 3 | 3 | 5 |
| 초기 주문 수 | 2 | 4 | 4 |
| State Dimension | 7 | 11 | 13 |
| Action Dimension | 5 | 5 | 7 |
| 주문 타이머 | 8~12 | 16~24 | 36~48 |

- Gymnasium 기반 사용자 정의 강화학습 환경
- Strict Global FIFO 기반 주문 처리
- 재료 추가 순서 및 피자 레시피 제약 적용
- 매 스텝마다 모든 대기 주문의 타이머 감소
- 모든 주문이 처리되거나 만료되면 에피소드 종료

## 4. Experimental Process

### 4.1. REINFORCE

| 실험 | 주요 실험 조건 | 주문 성공률 |
|---|---|---:|
| Experiment 1 | 초기 보상 구조 적용 | 0.00% |
| Experiment 2 | 타임아웃 페널티 강화 (-50) | 0.00% |
| Experiment 3 | 정확한 서빙 보상 강화 (+150) | 0.00% |

보상 구조를 변경하였음에도 유의미한 학습 성능 개선이 나타나지 않았다.

재료 추가 순서 제약과 희소 보상으로 인한 성공 경로 탐색의 어려움, Monte Carlo Return 기반 정책 경사 추정의 높은 분산 가능성을 주요 원인으로 판단하였다.

이를 개선하기 위해 REINFORCE with Baseline 알고리즘을 도입하였다.

### 4.2. REINFORCE with Baseline

| 실험 | 주요 실험 조건 | 주문 성공률 |
|---|---|---:|
| Experiment 1 | Baseline 도입 | 0.00% |
| Experiment 2 | 타임아웃 페널티 강화 (-50) | 0.00% |
| Experiment 3 | 정확한 서빙 보상 강화 (+150) | 65.00% |
| Experiment 4 | 주문 타이머 확장 (8~12) | 100.00% |
| Experiment 5 | 주문 수 및 타이머 확장 (4개, 16~24) | 99.75% |
| Experiment 6 | Stage 3 환경 확장 (24~36) | 8.00% |
| Experiment 7 | Stage 3 주문 타이머 확장 (36~48) | 43.50% |

※ Seed 42 기준 마지막 100에피소드의 주문 성공률

## 5. Hyperparameters

| Parameter | Value |
|---|---|
| Training Episodes | 2,000 |
| Learning Rate | 0.001 |
| Discount Factor (γ) | 0.99 |
| Optimizer | Adam |
| Hidden Layers | 128, 64 |
| Activation Function | ReLU |
| Policy Output | Softmax |
| Value Loss | MSE Loss |
| Training Device | CPU |
| Random Seeds | 42, 123, 2026 |

※ REINFORCE with Baseline 최종 모델 기준

## 6. Final Results

### Stage 1

| Seed | Average Reward | Success Rate | Timeout Rate |
|---|---:|---:|---:|
| 42 | 299.13 | 100.00% | 0.00% |
| 123 | 288.45 | 97.50% | 2.50% |
| 2026 | 294.08 | 99.00% | 1.00% |
| **Mean** | **293.89** | **98.83%** | **1.17%** |

### Stage 2

| Seed | Average Reward | Success Rate | Timeout Rate |
|---|---:|---:|---:|
| 42 | 595.06 | 99.75% | 0.25% |
| 123 | 588.85 | 99.00% | 1.00% |
| 2026 | 590.32 | 99.25% | 0.75% |
| **Mean** | **591.41** | **99.33%** | **0.67%** |

※ 각 시드별 마지막 100에피소드 기준

세 가지 랜덤 시드에서 일관되게 높은 주문 성공률을 기록하여 Stage 1 및 Stage 2 최종 모델의 학습 성능에 대한 재현성과 안정성을 확인하였다.

## 7. Text-based Rendering

최종 학습된 모델을 활용하여 단일 에피소드의 실행 과정을 텍스트 기반 렌더링으로 시연하였다.

- 스텝별 에이전트 행동
- 현재 조리대의 재료 상태
- FIFO 주문 목록 및 남은 타이머
- 행동별 보상 및 누적 보상
- 주문 성공 및 타임아웃 여부

| 구분 | Stage 1 | Stage 2 |
|---|---:|---:|
| Total Steps | 7 | 13 |
| Total Reward | 299.30 | 598.70 |
| Successful Orders | 2 / 2 | 4 / 4 |
| Success Rate | 100.00% | 100.00% |
| Timeout Rate | 0.00% | 0.00% |

※ Seed 42 기반 단일 에피소드 실행 결과

두 Stage 모두 불필요한 행동 없이 최소 스텝으로 모든 주문을 처리하였다.

## 8. Limitations & Further Development

Stage 1 및 Stage 2에서는 높은 주문 성공률을 달성하였으나, Stage 3에서는 메뉴와 재료의 증가에 따른 상태 및 행동 공간 확장으로 학습 성능이 저하되었다.

주문 타이머를 추가로 확장하였음에도 충분한 학습 성능을 확보하지 못하였다.

이에 따라 에피소드 종료 후 Monte Carlo Return을 기반으로 정책을 업데이트하는 기존 방식에서 벗어나, TD Learning 기반의 Actor-Critic 알고리즘으로 발전시켰다.

## 9. Requirements

- Python
- Gymnasium
- PyTorch
- NumPy
- Matplotlib

```bash
pip install gymnasium torch numpy matplotlib
```

## 10. Conclusion

기본 REINFORCE 알고리즘의 학습 한계를 분석하고, REINFORCE with Baseline 도입 및 단계별 실험 조건 조정을 통해 학습 성능을 개선하였다.

최종적으로 Stage 1에서 평균 98.83%, Stage 2에서 평균 99.33%의 주문 성공률을 달성하였으며, 세 가지 랜덤 시드를 활용하여 학습 성능의 재현성을 확인하였다.

Stage 3 환경에서 확인된 학습 한계를 바탕으로 Actor-Critic 알고리즘을 적용하여 후속 실험을 진행하였다.
