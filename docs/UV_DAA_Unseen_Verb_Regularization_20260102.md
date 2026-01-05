# UV (Unseen Verb) 성능 개선을 위한 DAA 수정 사항

**작성일**: 2026-01-02  
**프로젝트**: LAIN_Exp (DAA - Decompose, Align, and Adapt)  
**목표**: UV 설정에서 Unseen verb 성능 저하 문제 해결

---

## 1. 문제 분석

### 1.1 현상
- UV (Unseen Verb) 설정에서 Unseen verb 성능이 과도하게 떨어짐
- 다른 설정 (UO, RF-UC, NF-UC)에서는 Unseen 성능이 어느 정도 나옴

### 1.2 원인 분석

| 설정 | Unseen 정의 | Seen에서 공유하는 정보 |
|------|------------|----------------------|
| **UV** | **20개 verb** (84 HOI) | **없음** - verb 자체가 Unseen |
| **UO** | 특정 object와의 조합 | **verb는 Seen** - 같은 verb가 다른 object에서 학습됨 |
| **RF/NF-UC** | Rare/Non-rare 조합 | **verb는 대부분 Seen** - 다른 조합에서 학습됨 |

**UV의 특수성**: 
- Unseen verb는 학습 데이터에 **전혀 등장하지 않음**
- DAA 모듈의 학습 가능한 파라미터들(`daa_text_proj`, `attribute_attention`, `adaptive_gating`)이 **Seen verb에서만 gradient를 받음**
- 결과적으로 DAA가 Seen verb에 overfitting되어 Unseen verb에 **noise**를 추가

### 1.3 설계 의도 vs 실제 동작

**설계 의도**:
- LLM attribute 정보 (pose, contact, spatial)를 CLIP text encoder로 인코딩
- Unseen verb도 라벨 + LLM 정보 + CLIP 인코더로 인식
- CLIP의 zero-shot 일반화 능력 활용

**실제 문제**:
- `daa_text_proj` (512→768 projection)가 Seen verb 패턴에 맞춰 학습됨
- Unseen verb의 LLM embedding이 왜곡됨
- DAA logits이 base CLIP logits보다 Unseen verb에서 부정확

---

## 2. 해결 방안

### 2.1 방안 1: Unseen Verb KL-Divergence Regularization

**핵심 아이디어**: Unseen verb에 대해 DAA가 base CLIP의 일반화를 따르도록 regularization

```python
# LAIN.py에 추가된 함수
def compute_unseen_verb_regularization(self):
    """
    UV 설정에서 Unseen verb에 대해 DAA가 base CLIP을 따르도록 KL-divergence 추가
    - Temperature scaling (τ=2.0)으로 softer distribution 사용
    - Knowledge distillation 스타일
    """
    # Unseen verb indices (UV 설정의 20개 verb)
    unseen_verb_idx = [2, 19, 26, 34, 38, 42, 56, 62, 76, 79, 
                       80, 84, 91, 92, 97, 99, 100, 106, 114, 41]
    
    temperature = 2.0
    
    # Extract unseen verb logits only
    base_unseen = base_logits[:, unseen_verb_idx] / temperature
    daa_unseen = daa_logits[:, unseen_verb_idx] / temperature
    
    # KL-divergence: DAA should follow base CLIP for unseen verbs
    kl_loss = F.kl_div(
        F.log_softmax(daa_unseen, dim=-1),
        F.softmax(base_unseen, dim=-1),  # detached
        reduction='batchmean'
    )
    
    return kl_loss
```

**효과**:
- Unseen verb에 대해서는 DAA가 noise를 추가하지 않고 CLIP의 판단을 따름
- Seen verb에서는 기존대로 DAA가 attribute 정보를 활용

### 2.2 방안 2: Text Projection 고정

**핵심 아이디어**: `daa_text_proj`를 학습하지 않고 고정하여 LLM embedding 왜곡 방지

```python
# main.py에서 daa_text_proj 고정 옵션 추가
if 'daa_text_proj' in n:
    if getattr(args, 'freeze_text_proj', False):
        p.requires_grad = False
        print(f"[DAA] Freezing {n} to preserve LLM embeddings for unseen verbs")
    else:
        p.requires_grad = True
```

**효과**:
- LLM이 생성한 attribute embedding이 그대로 보존됨
- Unseen verb의 attribute 정보가 왜곡되지 않음

---

## 3. 코드 변경 사항

### 3.1 수정된 파일

| 파일 | 변경 내용 |
|------|----------|
| `models/LAIN.py` | `compute_unseen_verb_regularization()` 함수 추가, base/daa logits 캐싱 |
| `main.py` | `daa_text_proj` 고정 옵션 추가 |
| `utils/args.py` | 새 인자 추가 (`--unseen_verb_reg_weight`, `--freeze_text_proj`) |
| `scripts/training/UV_DAA.sh` | 새 인자 적용 |

### 3.2 새로 추가된 인자

```bash
# utils/args.py
--unseen_verb_reg_weight  # KL-divergence loss 가중치 (기본값: 0.1)
--freeze_text_proj        # daa_text_proj 고정 여부 (flag)
```

### 3.3 UV 설정의 Unseen Verb 목록 (20개)

```python
# models/LAIN.py에 정의
UNSEEN_VERB_IDX_UV = [2, 19, 26, 34, 38, 42, 56, 62, 76, 79, 
                      80, 84, 91, 92, 97, 99, 100, 106, 114, 41]

# verb names:
# inspect, tag, swing, squeeze, herd, install, stop_at, sign, feed, toast,
# hose, move, stab, sail, dribble, ride, scratch, block, wear, park
```

### 3.4 Loss 구성 변경

**기존**:
```
total_loss = interaction_loss + attr_loss × attr_loss_weight
```

**변경 후**:
```
total_loss = interaction_loss 
           + attr_loss × attr_loss_weight 
           + unseen_verb_reg × unseen_verb_reg_weight
```

---

## 4. 실험 설정

### 4.1 학습 스크립트 (UV_DAA.sh)

```bash
torchrun ... main.py \
    --dataset hicodet --zs --zs_type unseen_verb --num_classes 117 \
    --use_attributes \
    --attr_rank 64 \
    --attr_loss_weight 0.5 \
    --attr_combine_weight 0.5 \
    --unseen_verb_reg_weight 0.1 \   # NEW: KL-divergence weight
    --freeze_text_proj \              # NEW: Freeze text projection
    --lr-vit 1e-4 --lr-head 1e-3 \
    --epochs 20
```

### 4.2 WandB 로깅 항목

| 항목 | 설명 |
|------|------|
| `interaction_loss` | 기본 HOI detection loss |
| `attribute_loss` | DAA attribute branch loss |
| `unseen_verb_reg` | Unseen verb KL-divergence (NEW) |
| `weighted_unseen_verb_reg` | 가중치 적용된 KL loss |
| `total_loss` | 전체 loss 합계 |

---

## 5. 기대 효과

1. **Unseen verb 성능 개선**: DAA가 Unseen verb에 noise를 추가하지 않고 CLIP의 일반화를 따름

2. **Seen verb 성능 유지**: Seen verb에서는 기존대로 attribute 정보 활용

3. **학습 안정성**: KL-divergence가 DAA와 base CLIP 간의 일관성 유지

---

## 6. 추후 실험 방향

### 6.1 하이퍼파라미터 튜닝

| 파라미터 | 현재값 | 테스트 범위 |
|---------|--------|------------|
| `unseen_verb_reg_weight` | 0.1 | 0.05, 0.1, 0.2, 0.5 |
| `attr_combine_weight` | 0.5 | 0.2, 0.3, 0.5 |
| Temperature (τ) | 2.0 | 1.0, 2.0, 4.0 |

### 6.2 추가 실험 아이디어

1. **Unseen verb에 대해 attr_combine_weight 감소**: Unseen verb에서는 DAA 기여도를 낮추기

2. **Seen/Unseen 분리 학습**: Seen verb에서만 attribute loss 계산, Unseen에서는 KL만 계산

3. **Attribute Consistency Loss**: LLM attribute embedding과 CLIP verb embedding 간 일관성 학습

---

## 7. 참고 사항

### 7.1 UV 설정 특성

- **Unseen HOI**: 84개 (20개 verb × 다양한 object 조합)
- **Seen verb**: 97개
- **학습 데이터**: Unseen verb를 포함하는 이미지가 완전히 제외됨

### 7.2 관련 파일 위치

```
LAIN_Exp/
├── models/
│   └── LAIN.py                    # 핵심 모델 (수정됨)
├── main.py                        # 학습 진입점 (수정됨)
├── utils/
│   └── args.py                    # 인자 정의 (수정됨)
├── scripts/training/
│   └── UV_DAA.sh                  # UV 학습 스크립트 (수정됨)
└── docs/
    └── UV_DAA_Unseen_Verb_Regularization_20260102.md  # 이 문서
```

---

**작성자**: GitHub Copilot  
**최종 수정**: 2026-01-02
