# CoRe-CLIP / NACLIP 실행 및 분석 보고서

## 1. 개요

CoRe-CLIP은 training-free OVSS plug-in이다. 기존 OVSS base method인 NACLIP, SCLIP, ClearCLIP의 최종 patch feature와 text matching 흐름 사이에 구조적 routing을 삽입하는 방식으로 평가했다. baseline은 CoRe-CLIP을 적용하지 않은 원래 방법만을 의미한다.

핵심 아이디어는 Layer 2의 local top-K affinity를 구조적 support selection prior로 사용하고, 선택된 support를 이용해 raw final-layer patch feature를 text matching 전에 다시 aggregation하는 것이다. 최종 설정은 Layer 2 routing source, `route_window=5`, `route_topk=7`, `route_temp=12`, boundary-aware routing off, PAMR off, DenseCRF off이다.

## 2. 실험 환경

작업 경로:

```bash
cd /home/elicer/NACLIP
```

환경 활성화:

```bash
source /home/elicer/ovss_env/bin/activate
```

2026-05-18에 확인한 환경:

```text
Python 3.10.14
PyTorch 2.1.2+cu121
CUDA 12.1
GPU: NVIDIA A100 80GB PCIe
NVIDIA driver: 535.183.06
```

주요 스크립트:

```text
scripts/run_coreclip_smoothing_ablation.py
scripts/run_coreclip_voc21_diagnostic_ablation.py
scripts/run_coreclip_context_ade_diagnostic_ablation.py
eval.py
```

## 3. 실행 매뉴얼

### 환경 활성화

```bash
cd /home/elicer/NACLIP
source /home/elicer/ovss_env/bin/activate
```

### baseline 실행

아래는 VOC21 NACLIP ViT-B/16 baseline의 확인된 실행 예시이다.

```bash
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode none --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_none
```

여기서 baseline은 `--core_ablation_mode none`이다. 동일한 패턴으로 `cfg_context59_naclip_vitb16_ablation.py`, `cfg_ade20k_naclip_vitb16_ablation.py`를 사용하면 Context59와 ADE20K를 실행할 수 있다.

### CoRe-CLIP 실행

아래는 VOC21 NACLIP ViT-B/16 CoRe-CLIP 실행 예시이다.

```bash
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode core_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_core_feature
```

핵심 옵션:

```text
--core_ablation_mode core_feature
--route_layer 1
--route_window 5
--route_topk 7
--route_temp 12
--route_lam 1.0
--pamr off
```

이 코드에서 `--route_layer 1`은 보고서 서술 기준의 Layer 2 routing source에 해당한다.

### ablation 실행

Priority 1 smoothing-style ablation을 재현하려면 다음 wrapper를 사용할 수 있다. 이 명령은 재현용으로 정리한 명령이며, 실행 전 생성 config를 확인하는 것이 좋다.

```bash
python scripts/run_coreclip_smoothing_ablation.py --priority p1
```

NACLIP, SCLIP, ClearCLIP에 대해 baseline, post-logit propagation, CoRe-CLIP을 비교하는 cross-method verification은 다음 명령으로 재현할 수 있다.

```bash
python scripts/run_coreclip_smoothing_ablation.py --priority p2
```

두 묶음을 모두 실행하려면 다음을 사용할 수 있다.

```bash
python scripts/run_coreclip_smoothing_ablation.py --priority all
```

### diagnostic 실행

VOC21 diagnostic ablation:

```bash
python scripts/run_coreclip_voc21_diagnostic_ablation.py
```

Context59/ADE20K diagnostic ablation의 실제 resume 명령:

```bash
python scripts/run_coreclip_context_ade_diagnostic_ablation.py --resume-out /home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638
```

### 결과 CSV 확인

주요 결과 파일:

```text
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/results.csv
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/priority1_table.tex
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/priority2_table.tex
/home/elicer/NACLIP/results/coreclip_voc21_diagnostic_ablation_20260515_085422/diagnostic_voc21.csv
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/diagnostic_context59_ade20k_with_voc21.csv
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/compact_3dataset_table.tex
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/seed_std.csv
```

## 4. 주요 실험 결과

NACLIP ViT-B/16 기준 3-dataset smoothing-style ablation 결과:

| Method | VOC21 | Context59 | ADE20K | Avg. |
|---|---:|---:|---:|---:|
| Baseline | 58.88 | 35.19 | 17.42 | 37.16 |
| Full-window uniform feature aggregation | 57.05 | 34.02 | 16.40 | 35.82 |
| Random-window feature aggregation | 55.78 | 33.56 | 16.06 | 35.13 |
| Deterministic nearest-K uniform aggregation | 59.86 | 35.76 | 17.62 | 37.75 |
| Deterministic nearest-K random aggregation | 59.77 | 35.73 | 17.60 | 37.70 |
| Final-layer affinity feature aggregation | 60.27 | 36.43 | 18.20 | 38.30 |
| Post-logit Layer-2 affinity propagation | 63.35 | 37.69 | 18.57 | 39.87 |
| Layer-2 top-K support + uniform weights | 63.54 | 37.50 | 18.46 | 39.83 |
| Layer-2 top-K support + random weights | 63.45 | 37.48 | 18.44 | 39.79 |
| CoRe-CLIP | 63.51 | 37.72 | 18.72 | 39.98 |

해석:

Generic local smoothing만으로는 성능 향상을 설명할 수 없다. Full-window uniform aggregation과 random-window aggregation은 baseline보다 낮다. Deterministic nearest-K aggregation은 작은 향상을 만들지만 CoRe-CLIP과 큰 차이가 있다.

Final-layer affinity feature aggregation은 baseline보다 좋아지지만 Layer-2 routing을 사용하는 방법보다 약하다. Post-logit Layer-2 affinity propagation은 강하고 CoRe-CLIP과 수치적으로 가깝다. CoRe-CLIP은 VOC21, Context59, ADE20K의 3-dataset 평균에서 가장 높다.

## 5. 분석 내용

### 왜 Layer 2인가

CoRe-CLIP은 final-layer feature 자체의 semantic score를 그대로 smoothing하는 것이 아니라, 더 얕은 Layer 2의 local affinity를 support selection prior로 사용한다. Layer 2는 최종 text-aligned feature보다 지역 구조와 경계 이전의 patch 관계를 더 잘 보존하는 경향이 있어, 같은 local window 안에서도 어떤 patch를 support로 선택할지에 중요한 신호를 제공한다.

실험적으로도 final-layer affinity feature aggregation의 평균은 `38.30`이고, Layer-2 top-K support를 쓰는 uniform/random weight 변형은 각각 `39.83`, `39.79`이다. 이는 weighting보다 support selection이 더 큰 영향을 준다는 근거다.

### 왜 generic smoothing이 아닌가

Full-window uniform feature aggregation은 평균 `35.82`, random-window feature aggregation은 평균 `35.13`으로 baseline 평균 `37.16`보다 낮다. 즉 주변 patch를 단순히 섞는 방식은 오히려 성능을 떨어뜨린다.

Deterministic nearest-K uniform/random aggregation은 평균 `37.75`, `37.70`으로 baseline보다 조금 높지만 CoRe-CLIP의 `39.98`에는 미치지 못한다. 따라서 CoRe-CLIP의 이득은 단순 local averaging이나 random mixing이 아니라 Layer-2 affinity가 선택한 support에서 나온다.

### post-logit과 CoRe-CLIP의 관계

Post-logit Layer-2 affinity propagation은 text matching 이후 logit map을 propagation한다. CoRe-CLIP은 text matching 이전의 raw final-layer patch feature를 re-aggregate한다. 두 방식 모두 Layer-2 top-K support를 사용하므로 성능이 가깝다.

다만 CoRe-CLIP은 feature-before-text 단계에서 동작하는 기본 formulation이고, cosine-softmax weighting을 사용했을 때 3-dataset 평균 `39.98`로 가장 높았다. Post-logit 방식은 강한 비교군이지만 최종 formulation은 CoRe-CLIP이다.

### old Table 3 naming issue

이전 Table 3의 "Uniform affinity / Random affinity" 이름은 generic smoothing으로 해석하면 오해가 생긴다. 확인된 원인은 constant/random score를 만든 뒤 top-K를 수행한 구조였고, 이로 인해 degenerate directional support가 발생했다.

VOC21 diagnostic에서 old uniform affinity는 `50.05`, old random affinity는 `54.31`이었다. 이는 새 full-window uniform aggregation `57.05`, deterministic nearest-K uniform aggregation `59.86`, CoRe-CLIP `63.51`과 다른 실험이다. 따라서 해당 변형을 언급할 때는 constant-score top-K routing, random-score top-K routing으로 이름을 바꾸는 것이 정확하다.

## 6. 재현 시 주의사항

- Fixed routing configuration을 유지해야 한다: `route_layer=1`, `route_window=5`, `route_topk=7`, `route_temp=12`, `route_lam=1.0`.
- 보고서 기준으로 `route_layer=1`은 Layer 2 routing source를 뜻한다.
- PAMR과 DenseCRF는 사용하지 않는다.
- Boundary-aware routing은 off로 둔다.
- Random aggregation 계열은 seed별 결과가 있으므로 평균과 표준편차를 함께 확인한다.
- `seed_std.csv` 기준 random 변형의 표준편차는 작지만, 재현 시 seed를 명시하는 것이 좋다.
- SCLIP에는 dagger marker를 붙이지 않는다.
- baseline은 CoRe-CLIP을 적용하지 않은 원래 방법만 의미한다.
- NACLIP, SCLIP, ClearCLIP을 CoRe-CLIP 삽입 대상 방법으로 설명할 때는 base method라고 쓴다.
- 현재 worktree에는 많은 기존 수정/미추적 파일이 있으므로 문서 제출 전 `git diff`와 `git status --short`를 확인해야 한다.

## 7. 결론

CoRe-CLIP의 성능 향상은 generic smoothing으로 설명되지 않는다. Full-window 또는 random local aggregation은 baseline보다 낮고, deterministic nearest-K aggregation도 제한적인 개선만 보인다.

핵심 요인은 Layer-2 affinity 기반 top-K support selection이다. Uniform/random weighting으로 바꾸어도 Layer-2 support를 유지하면 CoRe-CLIP과 매우 가까운 성능이 나오며, cosine-softmax weighting을 사용하는 CoRe-CLIP formulation이 3-dataset 평균에서 가장 좋은 결과를 보였다.
