# PROMPTS.md

## 1. Project

This document records Codex/AI-assisted execution and analysis prompts for the CoRe-CLIP / NACLIP experiments.

CoRe-CLIP is a training-free OVSS plug-in evaluated in the NACLIP repository. The main formulation uses Layer-2 local top-K affinity as a structural routing prior and re-aggregates raw final-layer patch features before text matching. The fixed main configuration used in the documented ViT-B/16 diagnostic runs is:

- routing source: Layer 2, implemented as `--route_layer 1` in this codebase
- `route_window = 5`
- `route_topk = 7`
- `route_temp = 12`
- `route_lam = 1.0`
- boundary-aware routing: off
- PAMR: off
- DenseCRF: off

In this document, NACLIP, SCLIP, and ClearCLIP are called base methods when describing methods into which CoRe-CLIP is inserted. The term baseline is reserved for the unmodified original method without CoRe-CLIP.

## 2. Environment

Repository:

```bash
cd /home/elicer/NACLIP
```

Environment activation:

```bash
source /home/elicer/ovss_env/bin/activate
```

Observed environment on 2026-05-18:

```text
Python 3.10.14
PyTorch 2.1.2+cu121
torch.version.cuda = 12.1
torch.cuda.is_available() = True
torch.cuda.device_count() = 1
GPU = NVIDIA A100 80GB PCIe
NVIDIA driver = 535.183.06
GPU memory = 81920 MiB
```

Git remote observed on 2026-05-18:

```text
origin https://github.com/sinahmr/NACLIP.git
```

## 3. Prompt Log

### Prompt 1: Inspect repository and evaluation scripts

- Date or approximate stage: initial setup and audit stage.
- Purpose: inspect repository structure, configs, scripts, and existing results before assuming paths.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
You are working in /home/elicer/NACLIP. Before running or documenting any experiment, inspect the repository structure, available scripts, configs, result directories, CSV files, LaTeX tables, and logs. Do not assume paths. Identify evaluation entry points for NACLIP, SCLIP, ClearCLIP, and CoRe-CLIP, and summarize the confirmed files that should be used for table reproduction.
```

- Commands executed:

```bash
cd /home/elicer/NACLIP
git status --short
rg --files
find /home/elicer/NACLIP/results -maxdepth 3 -type f
sed -n '1,240p' scripts/run_coreclip_smoothing_ablation.py
sed -n '1,260p' scripts/run_coreclip_voc21_diagnostic_ablation.py
sed -n '1,260p' scripts/run_coreclip_context_ade_diagnostic_ablation.py
```

- Outputs/results: confirmed runner scripts under `scripts/`, generated configs under `configs/coreclip_*`, and result artifacts under `results/coreclip_smoothing_ablation_20260515_052553`, `results/coreclip_voc21_diagnostic_ablation_20260515_085422`, and `results/coreclip_context_ade_diagnostic_ablation_20260515_091638`.
- Notes: the worktree already contained many pre-existing modified and untracked code/config files; documentation generation should not alter them.

### Prompt 2: Run NACLIP baseline and CoRe-CLIP

- Date or approximate stage: main NACLIP ViT-B/16 evaluation stage.
- Purpose: run the NACLIP ViT-B/16 baseline and CoRe-CLIP with the fixed configuration.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
Run NACLIP ViT-B/16 on VOC21, Context59, and ADE20K with PAMR off. Compare the unmodified baseline against CoRe-CLIP. Use Layer 2 routing, route_window=5, route_topk=7, route_temp=12, route_lam=1.0, no boundary-aware routing, no PAMR, and no DenseCRF. Save logs, commands, CSV summaries, and generated table files under a timestamped results directory.
```

- Commands executed:

```bash
cd /home/elicer/NACLIP
source /home/elicer/ovss_env/bin/activate
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode none --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_none
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode core_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_core_feature
```

- Outputs/results: NACLIP VOC21 baseline `58.89` in `results.csv`; diagnostic table uses `58.88` from the VOC21 diagnostic CSV. CoRe-CLIP VOC21 `63.51`. Context59 baseline `35.19`, CoRe-CLIP `37.72`. ADE20K baseline `17.42`, CoRe-CLIP `18.72`.
- Notes: Context59 and ADE20K baseline/CoRe-CLIP values were reused from `results/coreclip_smoothing_ablation_20260515_052553/results.csv`.

### Prompt 3: Priority 1 smoothing ablation

- Date or approximate stage: Priority 1 ablation stage.
- Purpose: test whether the gain can be explained by generic local smoothing.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
Run Priority 1 smoothing-style ablations for NACLIP ViT-B/16 on VOC21, Context59, and ADE20K. Include baseline, deterministic nearest-K uniform feature aggregation, deterministic nearest-K random feature aggregation with seeds 0/1/2, final-layer affinity feature aggregation, post-logit Layer-2 affinity propagation, and CoRe-CLIP. Use route_layer=1, route_window=5, route_topk=7, route_temp=12, route_lam=1.0, PAMR off, boundary off, and DenseCRF off. Save results.csv, priority1_table.tex, random seed statistics, logs, and commands.
```

- Reconstructed wrapper command:

```bash
cd /home/elicer/NACLIP
source /home/elicer/ovss_env/bin/activate
python scripts/run_coreclip_smoothing_ablation.py --priority p1
```

- Confirmed example commands from `results/coreclip_smoothing_ablation_20260515_052553/commands.txt`:

```bash
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode uniform_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_uniform_feature
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode random_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_random_feature_s0 --core_ablation_seed 0
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode final_affinity_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_final_affinity_feature
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode post_logit --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_post_logit
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode core_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_core_feature
```

- Outputs/results: confirmed in `results/coreclip_smoothing_ablation_20260515_052553/results.csv` and reused in `compact_3dataset_table.tex`.
- Notes: in this script, `uniform_feature` and `random_feature` mean deterministic nearest-K support, not full-window smoothing.

### Prompt 4: Cross-method verification

- Date or approximate stage: Priority 2 cross-method verification stage.
- Purpose: verify baseline, post-logit propagation, and CoRe-CLIP across NACLIP, SCLIP, and ClearCLIP.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
Run cross-method verification on NACLIP, SCLIP, and ClearCLIP with ViT-B/16 over VOC21, Context59, and ADE20K. For each base method, evaluate baseline, post-logit Layer-2 affinity propagation, and CoRe-CLIP. Use the same routing configuration as the main experiment: route_layer=1, route_window=5, route_topk=7, route_temp=12, route_lam=1.0, PAMR off, boundary off, and DenseCRF off. Save logs, commands, CSV rows, and a compact LaTeX table.
```

- Reconstructed wrapper command:

```bash
cd /home/elicer/NACLIP
source /home/elicer/ovss_env/bin/activate
python scripts/run_coreclip_smoothing_ablation.py --priority p2
```

- Confirmed example commands:

```bash
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_sclip_vitb16_ablation.py --backbone ViT-B/16 --arch vanilla --attn csa --std 0 --pamr off --core_ablation_mode none --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/sclip_voc21_none
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_sclip_vitb16_ablation.py --backbone ViT-B/16 --arch vanilla --attn csa --std 0 --pamr off --core_ablation_mode core_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/sclip_voc21_core_feature
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_clearclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn kk --std 0 --pamr off --core_ablation_mode core_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/clearclip_voc21_core_feature
```

- Outputs/results: confirmed in `results/coreclip_smoothing_ablation_20260515_052553/results.csv` and `priority2_table.tex`.
- Notes: SCLIP is written normally, without any dagger marker.

### Prompt 5: Audit old Table 3 discrepancy

- Date or approximate stage: naming discrepancy audit stage.
- Purpose: explain why old "Uniform affinity / Random affinity" results were much lower than the newer uniform/random aggregation results.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
Audit the old Table 3 discrepancy. Compare old Uniform affinity and Random affinity modes against the newer full-window uniform aggregation, random-window aggregation, deterministic nearest-K aggregation, Layer-2 top-K support with uniform/random weights, final-layer affinity, post-logit propagation, and CoRe-CLIP. Explain why the old Uniform affinity and Random affinity results are much lower, and identify whether the old labels are misleading.
```

- Commands executed:

```bash
cd /home/elicer/NACLIP
sed -n '1,220p' /home/elicer/NACLIP/results/coreclip_voc21_diagnostic_ablation_20260515_085422/diagnostic_voc21.csv
sed -n '1,260p' /home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/diagnostic_context59_ade20k_with_voc21.csv
find /home/elicer/NACLIP/results/exp5_affinity_ablation -maxdepth 3 -type f
```

- Outputs/results: old Uniform affinity on VOC21 was `50.05`, and old Random affinity was `54.31`. New full-window uniform feature aggregation was `57.05`, random-window feature aggregation was `55.78`, deterministic nearest-K uniform aggregation was `59.86`, and CoRe-CLIP was `63.51`.
- Notes: confirmed reason: constant/random score followed by top-K resulted in degenerate directional support. The old labels are misleading if read as generic smoothing. If discussed, they should be renamed as constant-score top-K routing and random-score top-K routing.

### Prompt 6: VOC21 diagnostic ablation

- Date or approximate stage: VOC21 diagnostic stage.
- Purpose: isolate support selection and weighting effects on VOC21.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
Run a VOC21 diagnostic ablation for NACLIP ViT-B/16 with the fixed routing setup. Include old uniform affinity, old random affinity, full-window uniform feature aggregation, random-window feature aggregation, shallow Layer-2 top-K support with uniform weights, shallow Layer-2 top-K support with random weights, final-layer affinity feature aggregation, post-logit Layer-2 affinity propagation, and CoRe-CLIP. Save the CSV, commands, logs, and LaTeX table.
```

- Reconstructed wrapper command:

```bash
cd /home/elicer/NACLIP
source /home/elicer/ovss_env/bin/activate
python scripts/run_coreclip_voc21_diagnostic_ablation.py
```

- Confirmed example command:

```bash
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_voc21_diagnostic_ablation/cfg_voc21_naclip_vitb16_diagnostic.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode shallow_topk_uniform_weight_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_voc21_diagnostic_ablation_20260515_085422/work_dirs/naclip_voc21_shallow_topk_uniform_weight_feature
```

- Outputs/results: `results/coreclip_voc21_diagnostic_ablation_20260515_085422/diagnostic_voc21.csv`.
- Notes: Layer-2 top-K support with uniform weights reached `63.54`, very close to CoRe-CLIP at `63.51`, supporting the conclusion that support selection is the dominant factor.

### Prompt 7: Context59/ADE20K diagnostic ablation

- Date or approximate stage: Context59/ADE20K diagnostic completion and resume stage.
- Purpose: extend the VOC21 diagnostic to Context59 and ADE20K and build the combined 3-dataset table.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
Resume the Context59/ADE20K diagnostic ablation in the existing output directory. Add full-window uniform aggregation, random-window aggregation with multiple seeds, Layer-2 top-K support with uniform weights, and Layer-2 top-K support with random weights. Reuse confirmed VOC21 diagnostic rows and Priority 1 rows where appropriate, then generate the combined 3-dataset CSV, compact LaTeX table, and seed standard deviation file.
```

- Actual command:

```bash
cd /home/elicer/NACLIP
source /home/elicer/ovss_env/bin/activate
python scripts/run_coreclip_context_ade_diagnostic_ablation.py --resume-out /home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638
```

- Outputs/results:

```text
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/diagnostic_context59_ade20k_with_voc21.csv
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/compact_3dataset_table.tex
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/seed_std.csv
```

- Notes: the combined table confirms the 3-dataset smoothing-style ablation values used in the report.

### Prompt 8: Generate LaTeX tables and analysis text

- Date or approximate stage: table and write-up stage.
- Purpose: produce compact tables and interpretation paragraphs for submission materials.
- Prompt text: Reconstructed prompt based on executed commands and results.

```text
Generate compact LaTeX tables and concise analysis text from the confirmed CSV files. The table should report VOC21, Context59, ADE20K, and the average for baseline, full-window uniform aggregation, random-window aggregation, deterministic nearest-K uniform aggregation, deterministic nearest-K random aggregation, final-layer affinity feature aggregation, post-logit Layer-2 affinity propagation, Layer-2 top-K support with uniform weights, Layer-2 top-K support with random weights, and CoRe-CLIP. Interpret whether the gain is explained by generic smoothing, final-layer affinity, post-logit propagation, or Layer-2 support selection. Do not add a dagger marker to SCLIP.
```

- Commands executed:

```bash
cd /home/elicer/NACLIP
sed -n '1,180p' /home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/compact_3dataset_table.tex
sed -n '1,200p' /home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/seed_std.csv
```

- Outputs/results: `compact_3dataset_table.tex` contains the final 10-row table. `seed_std.csv` confirms low variation for random-weight variants.
- Notes: the interpretation should state that generic local smoothing does not explain the gain, and that Layer-2 affinity-based support selection is the dominant factor.

## 4. Key Commands

Environment:

```bash
cd /home/elicer/NACLIP
source /home/elicer/ovss_env/bin/activate
```

Reconstructed wrapper command for Priority 1 NACLIP smoothing-style ablation. Verify generated configs before reuse:

```bash
python scripts/run_coreclip_smoothing_ablation.py --priority p1
```

Reconstructed wrapper command for cross-method verification. Verify generated configs before reuse:

```bash
python scripts/run_coreclip_smoothing_ablation.py --priority p2
```

Reconstructed wrapper command for all smoothing and cross-method runs. Verify generated configs before reuse:

```bash
python scripts/run_coreclip_smoothing_ablation.py --priority all
```

Reconstructed wrapper command for VOC21 diagnostic ablation. Verify generated configs before reuse:

```bash
python scripts/run_coreclip_voc21_diagnostic_ablation.py
```

Actual resume command for Context59/ADE20K diagnostic ablation:

```bash
python scripts/run_coreclip_context_ade_diagnostic_ablation.py --resume-out /home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638
```

Representative exact NACLIP baseline command:

```bash
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode none --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_none
```

Representative exact CoRe-CLIP command:

```bash
/home/elicer/ovss_env/bin/python eval.py --config configs/coreclip_smoothing_ablation/cfg_voc21_naclip_vitb16_ablation.py --backbone ViT-B/16 --arch reduced --attn naclip --std 5 --pamr off --core_ablation_mode core_feature --route_layer 1 --route_window 5 --route_topk 7 --route_temp 12 --route_lam 1.0 --work-dir /home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/work_dirs/naclip_voc21_core_feature
```

## 5. Result Files

Relevant result files:

```text
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/results.csv
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/priority1_table.tex
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/priority2_table.tex
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/random_feature_std.csv
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/commands.txt
/home/elicer/NACLIP/results/coreclip_smoothing_ablation_20260515_052553/logs/
/home/elicer/NACLIP/results/coreclip_voc21_diagnostic_ablation_20260515_085422/diagnostic_voc21.csv
/home/elicer/NACLIP/results/coreclip_voc21_diagnostic_ablation_20260515_085422/diagnostic_voc21_table.tex
/home/elicer/NACLIP/results/coreclip_voc21_diagnostic_ablation_20260515_085422/commands.txt
/home/elicer/NACLIP/results/coreclip_voc21_diagnostic_ablation_20260515_085422/logs/
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/diagnostic_context59_ade20k_with_voc21.csv
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/compact_3dataset_table.tex
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/seed_std.csv
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/commands.txt
/home/elicer/NACLIP/results/coreclip_context_ade_diagnostic_ablation_20260515_091638/logs/
/home/elicer/NACLIP/results/exp5_affinity_ablation/C0_cosine.log
/home/elicer/NACLIP/results/exp5_affinity_ablation/C1_uniform.log
/home/elicer/NACLIP/results/exp5_affinity_ablation/C2_random.log
```

## 6. Notes on Terminology

- Use base method for NACLIP, SCLIP, and ClearCLIP when describing methods into which CoRe-CLIP is inserted.
- Use baseline only for the unmodified original method without CoRe-CLIP.
- Do not use a dagger marker on SCLIP.
- Old "Uniform affinity / Random affinity" labels are misleading if interpreted as generic smoothing. The confirmed mechanism was constant/random score followed by top-K, which produced degenerate directional support. If these variants are discussed, use constant-score top-K routing and random-score top-K routing.
- The fixed main configuration is Layer-2 support selection, local `5 x 5` window, top-7 support, temperature 12, no boundary-aware routing, no PAMR, and no DenseCRF.
