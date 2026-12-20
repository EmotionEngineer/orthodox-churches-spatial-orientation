# Spatial Orientation of Orthodox Churches: Computational Geometry and Circular Statistics Pipeline

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![OpenStreetMap](https://img.shields.io/badge/Data-OpenStreetMap%20(ODbL)-green.svg)](https://www.openstreetmap.org/)

Open-source research reproducibility repository for automated spatial orientation analysis of historical Christian religious architecture in Eastern Europe (41.0°–60.5° N) using OpenStreetMap building footprints, local tangent metric projections (WGS84), high-precision solar ephemerides (Jean Meeus algorithms), and directional (circular) statistics.

---

## Repository Overview

This repository provides an end-to-end computational pipeline for empirical verification of the solar-liturgical orientation hypothesis in medieval and modern church architecture ($N = 1574$ building polygons).

### Pipeline Highlights
- **Spatial Geometry:** Automated extraction of longitudinal building construction axes using minimum bounding box (MRBB) optimization in local metric tangent projections.
- **Astronomical Modeling:** High-precision Julian and Gregorian solar rise ephemerides (refraction-corrected at horizon $h_0 = -0.8333^\circ$) based on Meeus algorithms.
- **Directional & Circular Statistics:** Axial data analysis on the semicircle $[0^\circ, 180^\circ]$ via angle doubling ($\theta' = 2\theta$), Rayleigh uniformity tests ($R_2, Z_2$), Jammalamadaka-Sarma circular correlation ($r_c$), paired Wilcoxon signed-rank tests, and Mardia-Watson-Wheeler multi-sample homogeneity tests.
- **Independent Validation:** Itemized verification on $N = 100$ control monuments against high-resolution satellite orthophotomaps ($\text{MAE} = 0.64^\circ$, median error $0.45^\circ$, $97\%$ within $\pm 2.5^\circ$).

---

## Repository Structure

```
orthodox-churches-spatial-orientation/
├── README.md                          # Repository documentation
├── LICENSE                            # MIT License
├── requirements.txt                   # Python dependencies
├── prepare_osm_dataset.py             # 5-stage OSM polygon filtering & Overpass pipeline
├── run_analysis.py                    # Complete statistical analysis & figure generation
├── analysis_results.json              # Machine-readable output metrics & p-values
├── храмы_данные_исследования.csv      # Processed dataset of N=1574 church axes & ephemerides
├── unified_churches_macro.json        # Raw OpenStreetMap polygon geometries
├── osm_filtering_audit_table.csv      # 5-stage polygon audit summary
├── osm_filtering_audit_itemized.csv   # Itemized audit of all 2418 candidate records
├── validation_100_churches.csv        # Benchmark sample of 100 control monuments
├── validation_results_itemized.csv    # Benchmark validation metrics against orthophotomaps
└── рис1..5_*.png                      # Publication-ready figures (300 DPI)
```

---

## Quick Start

### 1. Requirements & Installation

```bash
git clone https://github.com/EmotionEngineer/orthodox-churches-spatial-orientation.git
cd orthodox-churches-spatial-orientation
pip install -r requirements.txt
```

### 2. Run Complete Analysis Pipeline

```bash
python3 run_analysis.py
```

The script executes self-validating unit tests, fits all circular models, computes bootstrap and cluster confidence intervals, runs non-parametric hypothesis tests, and outputs publication figures.

---

## License & Attribution

- **Source Code:** [MIT License](LICENSE) — free for academic, commercial, and open-source use.
- **Data:** Derived from [OpenStreetMap](https://www.openstreetmap.org/) contributors under the [Open Database License (ODbL)](https://opendatacommons.org/licenses/odbl/).
