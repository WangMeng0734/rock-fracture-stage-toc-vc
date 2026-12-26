# TOC-VC Rock Fracture Stage Identification

Code, datasets, pre-trained model, and desktop GUI for acoustic emission (AE) rock fracture stage identification using a Tornado Optimizer with Coriolis Force (TOC) tuned soft-voting ensemble (TOC-VC).

## Repository Structure

```text
config.py
main1_data_audit_and_plots.py
main2_scaling_and_bounds.py
main3_ensemble_and_stats.py
main4_toc_vs_optimizers.py
main5_opening_validation.py
main5b_precursor_comparison.py
main5b_plotting.py
main6_shap_analysis.py
run_all.py
TOC_VC_GUI.py
requirements.txt
data/
  intact_9features.xlsx
  intact_12features.xlsx
  intact_raw_events.npz
  opening/
    G-C_01s_features.csv
    G-C_sync.npz
    S-C_01s_features.csv
    S-C_sync.npz
    G-R_01s_features.csv
    G-R_sync.npz
    S-R_01s_features.csv
    S-R_sync.npz
    G-D_01s_features.csv
    G-D_sync.npz
    S-D_01s_features.csv
    S-D_sync.npz
models/
  TOC_VC_OOF.pkl
  updated_all10_params.json
```

## Installation

Python 3.9+ is recommended.

```bash
pip install -r requirements.txt
```

## Usage

Run all scripts sequentially:

```bash
python run_all.py
```

Run selected steps:

```bash
python run_all.py 1 5 5b 6
```

Run individual scripts:

```bash
python main1_data_audit_and_plots.py
python main2_scaling_and_bounds.py
python main3_ensemble_and_stats.py
python main4_toc_vs_optimizers.py
python main5_opening_validation.py
python main5b_precursor_comparison.py
python main6_shap_analysis.py
```

Launch the desktop GUI using `models/TOC_VC_OOF.pkl`:

```bash
python TOC_VC_GUI.py
```

## Scripts

- `config.py`: Shared paths, model builders, soft-voting ensemble wrapper, and TOC optimizer.
- `main1_data_audit_and_plots.py`: Sample statistics, correlation matrices, scatter matrix, and saturation sensitivity.
- `main2_scaling_and_bounds.py`: TOC hyperparameter optimization for 10 classifiers and feature scaling comparison.
- `main3_ensemble_and_stats.py`: Feature ablation, OOF-weighted voting ensemble, repeated splits, McNemar tests, boundary sensitivity, and inference latency benchmark.
- `main4_toc_vs_optimizers.py`: LightGBM optimization comparison across Default, Random Search, Optuna TPE, and TOC.
- `main5_opening_validation.py`: Causal evaluation on 6 uniaxial rock specimens with tunnel-shaped openings.
- `main5b_precursor_comparison.py` and `main5b_plotting.py`: Precursor timing comparison between TOC-VC and traditional AE indicators.
- `main6_shap_analysis.py`: Probability-space KernelSHAP global, conditional lithology, and dependence analyses.
- `TOC_VC_GUI.py`: Tkinter GUI for single-window and batch stage identification.
