# Aperiodic Distributed MIMO for 3D Near-Field Beam Focusing (in progress)

A Python simulation framework for modeling spherical-wave propagation and three-dimensional near-field beam focusing using aperiodic distributed Multiple-Input Multiple-Output (MIMO) antenna arrays.

## Overview

In high-frequency and large-aperture wireless systems, users often operate within the radiative near-field (Fresnel region), where planar wavefront approximations break down. This project investigates how non-uniform, distributed panel topologies—such as multi-panel triangular towers—suppress grating lobes and achieve sharp spatial energy confinement in both range and angle compared to conventional uniform arrays.

## Key Capabilities

* **3D Array Topologies (`geometry.py`):** Generates single uniform planar arrays (UPAs), spatially separated multi-panel configurations, and uniform/aperiodic nine-panel triangular tower geometries.
* **Spherical-Wave Channel Modeling (`channel.py`):** Computes exact Euclidean distances and spherical-wave phase shifts across arbitrary 3D observation grids using vectorized NumPy broadcasting.
* **Near-Field Beamforming (`beamforming.py`):** Implements conjugate phase-matching for single-point 3D focusing and multi-point volumetric focusing with normalized total transmit power.
* **Spatial Focusing Metrics (`metrics.py`):** Evaluates normalized array gain (dB), 3 dB focal spot beamwidth (in azimuth, elevation, and depth/range), and peak grating-lobe levels.

## Repository Structure

| File | Description |
|---|---|
| `config.py` | Carrier frequency, wavelength, array dimensions, and simulation grid parameters. |
| `geometry.py` | Coordinate generators for planar panels and 3D triangular tower topologies. |
| `channel.py` | Exact 3D distance computation and spherical-wave channel response matrices. |
| `beamforming.py` | Point-focusing and volumetric multi-focus beamforming weight solvers. |
| `metrics.py` | Beamwidth, dB normalization, and sidelobe/grating-lobe evaluation metrics. |
| `plots.py` | 2D cross-section heatmaps and 3D array geometry visualization utilities. |
| `milestone_01_single_panel.py` | Baseline near-field focusing verification on a single planar panel. |
| `milestone_02_separated_panels.py` | Analysis of grating lobes introduced by inter-panel spacing. |
| `milestone_03_uniform_tower.py` | 3D beam focusing using a uniform 9-panel triangular tower. |
| `milestone_04_nonuniform_tower.py` | Grating-lobe suppression comparing uniform vs. aperiodic tower spacing. |
| `milestone_05_volumetric_focus.py` | Extension from point focusing to continuous 3D volumetric regions. |

## Setup & Usage

1. **Clone the repository and create a virtual environment:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
