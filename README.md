# Zero-Lookahead Amplitude-Clamped Adaptive Filtering for Ambulatory ECG Telemetry

**Open-Source DSP Implementation, Clinical Benchmark Suite & Embedded Firmware Profiler**  
**Author:** Abhinav Varma Kosuri  

---

## 1. Overview

This repository provides the complete, self-contained source code, benchmark evaluation suite, and embedded C99 firmware profiling harness for the preprint:

> **"Zero-Lookahead Amplitude-Clamped Adaptive Filtering for Ambulatory Electrocardiogram Telemetry"**  
> Abhinav Varma Kosuri

### Key Contribution
Standard normalized least mean squares (NLMS) adaptive filters distort diagnostic QRS complexes via gradient leakage, attenuating clinical $R$-peak amplitudes by $3.4\%$ on average across the dataset (and up to $12.7\%$ during rapid transients at $\mu=0.02$, exceeding $13.9\%$ on the worst $5\%$ of depolarizations). Conventional beat-gated remedies introduce 150–200 ms FIFO buffer latency to compensate for QRS detector group delay. 

This work introduces a **causal, zero-lookahead amplitude-clamped NLMS filter** that eliminates gradient leakage without buffer latency or auxiliary gating sensors:
- **Bit-shift envelope tracker:** Causal running envelope tracker using power-of-two decay ($\lambda = 1/16$, implemented via arithmetic bit-shift `>> 4` in Q15 fixed-point or `* 0.0625f` in single-precision FPU).
- **Self-normalizing thresholding:** Clamps tap adaptation ($\mu(n) = 10^{-4}$) during steep ventricular depolarizations when $\mathcal{A}(n) \ge \Theta_{\text{amp}} = 3.0$ for an 8-sample hold interval (32 ms at 250 Hz).
- **Embedded efficiency:** Requires only 48 direct MAC operations per sample (reduced to 34 MACs / 35 FPU multiplications in $O(1)$ ring-buffered C99 firmware with recursive sliding-window energy tracking), modeled via static ARM Cortex-M4F TRM instruction accounting at **144 cycles** ($2.25\ \mu\text{s}$ at 64 MHz, $0.056\%$ CPU utilization at 250 Hz) and occupying **164 bytes of static RAM**.
- **Clinical validation:** Evaluated across 28 non-overlapping 60-second segments from the PhysioNet MIT-BIH Arrhythmia Database (`mitdb`) and Noise Stress Test Database (`nstdb`) at $-6, 0, +6, +12$ dB input SNR, non-stationary coupling transitions, five physical stress regimes, beat-type stratification (`N` vs. `V`), step/impulse transients, $125$–$1000$ Hz scaling, and 13 synchronous ECG+accelerometer subjects from PhysioNet SensSmartTech.

---

## 2. Repository Structure

```text
.
├── Makefile                                    # Top-level build and evaluation targets
├── README.md                                   # Documentation and usage guide
├── requirements.txt                            # Python dependencies
├── LICENSE                                     # MIT License
│
├── src/
│   ├── dsp/                                    # Core Signal Processing Implementations
│   │   ├── adaptive_filters.py                 # Clamped NLMS, plain NLMS, VSS, Huber, SM-NLMS, IMU-gated, RLS
│   │   ├── gating.py                           # Annotation-gated, random/shifted controls, DePinto & Pan-Tompkins masks
│   │   └── qrs_detection.py                    # Pan-Tompkins QRS detector
│   ├── benchmarks/                             # Clinical Benchmarking & Evaluation Suite
│   │   ├── common.py                           # Auto-downloading dataset loaders, trial builders, and metrics
│   │   ├── run_benchmarks.py                   # 28-segment MIT-BIH + NSTDB evaluation & parameter sweeps
│   │   ├── run_dynamic_benchmarks.py           # Multi-sensor IMU & non-stationary coupling transitions
│   │   ├── evaluate_robust_baselines.py        # Baseline comparisons across noise types & gain mismatch
│   │   ├── run_extended_validation.py          # Sensitivity grid, beat/transient/fs audits, SensSmartTech & C99 parity
│   │   ├── generate_figures.py                 # Vector and raster figure generation
│   │   └── generate_paper_macros.py            # Export of benchmark metrics to LaTeX macros
│   └── profiling/                              # Embedded Firmware Execution Profiler
│       ├── profile_harness.c                   # C99 bare-metal implementation, verification & cycle model
│       └── Makefile                            # C harness build file (gcc/clang)
├── tests/                                      # Automated DSP, gating, and C99 parity unit tests
│   └── test_dsp.py
├── docs/                                       # Precomputed Benchmark & Profiling Outputs (JSON & TeX macros)
│   ├── benchmark_results.json
│   ├── benchmark_raw_trials.json
│   ├── dynamic_benchmark_results.json
│   ├── robust_baselines_results.json
│   ├── extended_validation_results.json
│   ├── mu_sweep_results.json
│   ├── rls_lambda_sweep.json
│   ├── trigger_detection_results.json
│   ├── blunting_results.json
│   ├── profiling_results.json
│   └── results_macros.tex
└── figures/                                    # Generated Figures (PDF & PNG)
    ├── system_block_diagram.pdf                # Figure 1: DSP signal flow & zero-lookahead clamp
    ├── waveform_comparison.pdf                 # Figure 2: Denoising waveforms & R-peak fidelity
    ├── validation_summary.pdf                  # Figure 3: Sensitivity grid, beat stratification & SensSmartTech
    └── ablation_breakdown.pdf                  # Figure 4: Performance trade-offs & ablation
```

*(Note: Required PhysioNet `mitdb`, `nstdb`, and `senssmarttech` records are automatically downloaded into `data/` via `wfdb` on first execution if not already cached locally.)*

---

## 3. Quick Start

### Prerequisites
- **Python**: 3.9+
- **C Compiler**: `gcc` or `clang` (C99 compatible)

### Step 1: Environment Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Run Unit Tests & Embedded Firmware Profiling
Run the unit and C99-vs-Python parity test suite:
```bash
make test
```
Compile and run the bare-metal C99 harness (`src/profiling/profile_harness.c`), verifying the `Q15` bit-shift envelope against `float32`, the extended `Q(15+6)` accumulator at 1000 Hz, the $O(1)$ recursive sliding-window energy tracker against direct dot-product energy, and the static ARM Cortex-M4F TRM cycle accounting:
```bash
make profile
```
**Output:**
```text
Validation: samples=10000, clamp_duty=3.4%, modeled_cycles_m4f=144, exec_time_us=2.25, cpu_util_250hz=0.056%, ram_bytes=164
Q15 bit-shift (>>4) envelope verification: max_error=0.000332, max_single_step_error=0.000031, verified=true
1000 Hz (>>6) Q15 naive max_error=0.001038 vs extended Q(15+6) max_error=0.000040
```
*(Running `make benchmarks` also executes the 15,000-sample MIT-BIH+NSTDB C99-vs-Python parity export into `docs/profiling_results.json`.)*

### Step 3: Run Clinical Benchmarks
Executes the evaluation pipeline across all 28 MIT-BIH and NSTDB segments across SNR regimes, non-stationary coupling transitions, and stress scenarios:
```bash
make benchmarks
```
This updates the JSON result files and `results_macros.tex` in `docs/`.

### Step 4: Regenerate Figures
Generates the figures in vector PDF and PNG formats into `figures/`:
```bash
make figures
```

---

## 4. Key Quantitative Metrics Verified (0 dB Input SNR, N=28)

| Metric | Clamped NLMS (Ours) | Plain NLMS ($\mu=0.002$) | Random Clamp Control | Shifted Window Control | DePinto Slope Gate | Pan-Tompkins (Buffered) |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| **$\Delta\text{SNR}$ (dB)** | **$+14.15 \pm 1.08$** | $+12.84 \pm 1.40$ | $+12.76 \pm 1.37$ | $+12.86 \pm 1.45$ | $+13.84 \pm 1.14$ | $+13.98 \pm 1.18$ |
| **$R$-Peak Preservation ($\rho_R$)** | **$99.8\%$** | $99.6\%$ | $99.6\%$ | $99.6\%$ | $99.8\%$ | $99.8\%$ |
| **Peak Absolute Error ($\text{MAE}_R$)** | **$2.45\%$** | $2.67\%$ | $2.69\%$ | $2.67\%$ | $2.54\%$ | $2.52\%$ |
| **QRS Correlation ($r_{\text{QRS}}$)** | **$0.9992$** | $0.9990$ | $0.9990$ | $0.9990$ | $0.9991$ | $0.9992$ |
| **Non-QRS Isoelectric $\text{SNR}_{\text{iso}}$ (dB)** | **$+7.01$** | $+5.66$ | $+5.58$ | $+5.68$ | $+6.72$ | $+6.86$ |
| **Clamp Duty Cycle** | **$4.5\%$** | --- | $4.4\%$ | $4.1\%$ | $15.0\%$ | $10.6\%$ |
| **Telemetry Buffer Latency** | **$0\ \text{ms}$** | $0\ \text{ms}$ | $0\ \text{ms}$ | $0\ \text{ms}$ | $46\ \text{ms}$ | $150\ \text{ms}$ |
| **Direct Vector Cost** | **$48\ \text{MACs}$** ($34$ recursive) | $48\ \text{MACs}$ | $48\ \text{MACs}$ | $48\ \text{MACs}$ | $48\ \text{MACs}$ | $48\ \text{MACs} + \text{QRS bank}$ |

---

## 5. License

This project is released under the **MIT License** (see [LICENSE](LICENSE)).
