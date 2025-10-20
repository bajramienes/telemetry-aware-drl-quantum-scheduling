# Telemetry-Aware DRL for Quantum Circuit Scheduling

This repository provides the source code and data for the paper  
**“Energy-Efficient Quantum Circuit Scheduling via Deep Reinforcement Learning with Real-Time Hardware Telemetry”** (2025).

## Overview
The framework integrates **real-time telemetry feedback** (energy, temperature, CPU utilization) into **Deep Reinforcement Learning** agents — PPO, SAC, and DDPG — to optimize quantum-circuit scheduling. Training runs continuously for multiple days (>10 000 episodes) to assess long-term stability, convergence, and energy efficiency.

## Features
- Multi-objective reward formulation combining quantum metrics (fidelity, SWAP count, depth) and physical telemetry  
- Continuous 9-day experiment with >10 000 episodes  
- Automated logging, visualization, and energy-performance dashboards  
- Reproducible results with daily charts and summary analytics  

## Structure
- `src/` – Core code for agents, environment, and telemetry integration  
- `results/` – Saved models, telemetry logs, and aggregated metrics  
- `charts/` – Vector-format plots and heatmaps for paper figures  


## Authors
Enes Bajrami,PhD(C) and Petre Lameski,PhD
Ss. Cyril and Methodius University - Faculty of Computer Science and Engineering
enes.bajrami@students.finki.ukim.mk


