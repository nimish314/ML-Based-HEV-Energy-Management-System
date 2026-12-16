# ML-Based-HEV-Energy-Management-System
Real-time powersplit optimization using hybrid machine learning models 
====================================================================================================
                  HYBRID ELECTRIC VEHICLE (HEV) POWER SPLIT OPTIMIZATION VIA ML
====================================================================================================

A data-driven Energy Management Strategy (EMS) developed in MATLAB to optimize real-time power 
allocation between the Internal Combustion Engine (ICE) and High-Voltage (HV) Battery in a Hybrid 
Electric Vehicle. By combining supervised machine learning classification (mdl_engine) with 
surrogate fuel and battery regression models (mdl_fuel, mdl_batt) inside a constrained grid-search 
optimizer, the controller reduces total fuel consumption by 5.09% compared to the baseline OEM 
control strategy.


----------------------------------------------------------------------------------------------------
TABLE OF CONTENTS
----------------------------------------------------------------------------------------------------

  1.  Project Overview & Key Results
  2.  Theoretical Background & Engineering Motivation
  3.  System Architecture & Control Flowchart
  4.  Dataset Structure & Telemetry Channels
  5.  Repository Structure & Project Artifacts
  6.  Step-by-Step Mathematical & Algorithmic Methodology
  7.  Setup & Execution Guide
  8.  Command Window Output
  9.  Graphical Results & Diagnostic Analysis
  10. Advantages of the Proposed Approach
  11. Disadvantages & Current Limitations
  12. Future Scope & Roadmap


----------------------------------------------------------------------------------------------------
1. PROJECT OVERVIEW & KEY RESULTS
----------------------------------------------------------------------------------------------------

In a Hybrid Electric Vehicle, continuously deciding how much traction power should come from the 
electric motor versus the internal combustion engine is essential for minimizing fuel consumption 
without over-stressing or prematurely degrading the high-voltage battery pack.

Evaluated over 539 discrete time steps (53.9 s at a 10 Hz sampling rate), the ML-driven optimizer 
outperformed the baseline OEM controller by keeping the vehicle in pure electric mode during 
low-speed launch and intelligently capping high battery discharge spikes during peak acceleration.

| Performance Metric       | Baseline OEM Controller | ML-Optimized Controller      | Net Improvement         |
| :----------------------- | :---------------------- | :--------------------------- | :---------------------- |
| Drive Cycle Duration     | 539 steps (53.9 s)      | 539 steps (53.9 s)           | Identical speed profile |
| Total Fuel Consumed      | 13.95 g                 | 13.24 g                      | -0.71 g burned          |
| Total Fuel Saved         | 0.00 g (Baseline)       | +0.71 g                      | +5.09% fuel savings     |
| EV-Only Launch Cutoff    | Static OEM threshold    | v < 27.5 kph (Engine = OFF)  | Zero low-speed fuel     |
| Battery Peak Protection  | Unconstrained           | Soft penalty above 45.0 kW   | Capped at ~49.5 kW      |


----------------------------------------------------------------------------------------------------
2. THEORETICAL BACKGROUND & ENGINEERING MOTIVATION
----------------------------------------------------------------------------------------------------

[ A. The HEV Power-Split Dilemma ]

Unlike conventional Internal Combustion Engine Vehicles (ICEVs) with a single mechanical energy 
source, a Parallel or Power-Split Hybrid Electric Vehicle possesses two degrees of freedom to 
satisfy driver wheel power demand (P_dem):

  - Thermal Path (ICE):
    Offers high energy density and sustained highway cruising capability, but suffers from poor 
    Brake Specific Fuel Consumption (BSFC) at low loads, low speeds, and rapid torque transients.

  - Electrical Path (HV Battery + Electric Machine):
    Delivers instantaneous torque with high efficiency (>90%) at low speeds and absorbs 
    regenerative braking energy, but is constrained by limited pack capacity, State-of-Charge 
    (SOC) charge-sustaining boundaries, and thermal C-rate limits.

[ B. Taxonomy of Energy Management Strategies (EMS) ]

  1. Rule-Based / Heuristic Controllers (Stock OEM):
     Rely on static lookup tables and deterministic thresholds (e.g., speed triggers, pedal 
     thresholds). While robust and computationally trivial, they cannot adapt to varying drive 
     cycles or coupled electro-thermal interactions.

  2. Global Optimal Control (Dynamic Programming / Pontryagin's Minimum Principle):
     Computes the theoretical global minimum fuel trajectory using Bellman's Principle of 
     Optimality. However, Dynamic Programming (DP) suffers from the curse of dimensionality and 
     requires prior knowledge of the entire future drive cycle, making it non-causal and 
     impossible to run directly in real-time ECUs.

  3. Data-Driven ML Surrogate Optimization (This Work):
     Bridges the gap between optimality and real-time feasibility. By training fast machine 
     learning surrogates (mdl_engine, mdl_fuel, mdl_batt) on high-fidelity powertrain telemetry, 
     the controller evaluates candidate power splits instantaneously at every 0.1 s control step 
     without solving stiff differential equations online.

[ C. Load Leveling & Peak Shaving Principles ]

The core physical mechanism driving the 5.09% fuel savings in this project is transient load 
leveling:

  - Low-Speed Electric Launch:
    At low vehicle speeds (v < 27.5 kph), engine pumping and friction losses dominate. The 
    classifier holds the ICE OFF, letting the electric motor handle launch cleanly.

  - Engine Operating Point Shifting:
    Once engaged at cruising speeds, the ICE is guided toward higher-efficiency torque-speed 
    regions rather than chasing rapid throttle fluctuations.

  - Battery Peak Shaving:
    During hard acceleration (t = 10 s to 25 s), the battery absorbs high-frequency power demand 
    spikes while a soft penalty (lambda = 0.08 above 45 kW) prevents excessive current draw that 
    would accelerate lithium-ion cell aging.


----------------------------------------------------------------------------------------------------
3. SYSTEM ARCHITECTURE & CONTROL FLOWCHART
----------------------------------------------------------------------------------------------------
<img width="751" height="851" alt="image" src="https://github.com/user-attachments/assets/0c203fcc-2884-41a8-9ebc-f119df2006ab" />

----------------------------------------------------------------------------------------------------
4. DATASET STRUCTURE & TELEMETRY CHANNELS
----------------------------------------------------------------------------------------------------

The framework operates on experimental vehicle CAN-bus / chassis dynamometer telemetry stored in:
File: _MConverter.eu_62105023 Test Data.csv (539 rows, sampled at 10 Hz / dt = 0.1 s)

Benchmark Vehicle : 2021 Toyota RAV4 Prime (AWD-e Plug-In Hybrid, CS Mode)

Data Repository   : Argonne National Laboratory (ANL) Downloadable Dynamometer
                    Database (D3) — 4WD Chassis Dyno Test ID 62105023
                    
Powertrain Setup  : 2.5L D-4S Gasoline Engine (24.3 MPa DI / 0.51 MPa PFI) +
                    Front Traction Motor/Generator + Rear Axle Electric Motor
                    
HV Battery Pack   : ~330 V Nominal Li-Ion (12.2% - 13.7% BECM SOC in CS Mode,
                    450 V Boosted Bus, 103.9 kW Max Discharge / 49.5 kW Regen)
                    
Telemetry Log     : 539 time steps sampled at 10 Hz (0 to 89 kph drive trace,
                    318 CAN-bus, Hioki power analyzer, and dyno channels)
                    

| Column Name        | Symbol         | Unit | Role in Pipeline                                         |
| :----------------- | :------------- | :--- | :------------------------------------------------------- |
| Time_s             | t              | s    | Time axis (-20.0 s pre-trigger to +33.8 s cruise)        |
| Vehicle_Speed_kph  | v              | kph  | ML input feature & speed-binning variable                |
| Drive_Torque_Nm    | T_drive        | N*m  | Used to compute total tractive power demand P_dem        |
| Battery_SOC_pct    | SOC            | %    | ML state input representing HV battery charge level      |
| Engine_Speed_rpm   | N_eng          | rpm  | Used to compute baseline mechanical engine power P_ICE   |
| Engine_Torque_Nm   | T_eng          | N*m  | Used to compute baseline mechanical engine power P_ICE   |
| Battery_Power_kW   | P_batt_OEM     | kW   | Baseline HV battery electrical power flow                |
| Fuel_Rate_gps      | m_dot_fuel_OEM | g/s  | Ground-truth OEM fuel consumption benchmark (13.95 g)    |


----------------------------------------------------------------------------------------------------
5. REPOSITORY STRUCTURE & PROJECT ARTIFACTS
----------------------------------------------------------------------------------------------------

| File / Artifact                      | Category         | Description                                              |
| :----------------------------------- | :--------------- | :------------------------------------------------------- |
| main_optimization.m                  | MATLAB Script    | Primary script for data loading, ML loop, and plotting   |
| mdl_engine.mat                       | ML Classifier    | Binary classifier predicting engine state (ON / OFF)     |
| mdl_fuel.mat                         | ML Regressor     | Surrogate model predicting fuel flow rate (g/s)          |
| mdl_batt.mat                         | ML Regressor     | Surrogate model predicting HV battery power draw (kW)    |
| _MConverter.eu_62105023 Test Data.csv| Telemetry Data   | Experimental 10 Hz vehicle test log (539 time steps)     |
| op.pdf                               | Graphical Output | 4-panel figure showing power split and fuel savings      |
| Project_Report.pdf / .docx           | Technical Report | Full report covering math modeling and ML validation     |
| Project_Presentation.pptx            | Slide Deck       | Executive presentation summarizing methodology & results |


----------------------------------------------------------------------------------------------------
6. STEP-BY-STEP MATHEMATICAL & ALGORITHMIC METHODOLOGY
----------------------------------------------------------------------------------------------------

[ Step 1: Signal Extraction & Mechanical Power Calculation ]

The script loads the 539-step telemetry dataset and computes physical powertrain quantities at each 
sample k = 1, 2, ..., 539:

    P_ICE(k)    = ( N_eng(k) * T_eng(k) * (2 * pi / 60) ) / 1000       [kW]
    P_dem(k)    = ( v(k) * T_drive(k) ) / 1000                         [kW]
    u_actual(k) = clip( P_ICE(k) / (P_ICE(k) + P_batt_OEM(k)), 0, 1 )

Samples with P_ICE(k) > 0.5 kW are labeled ON to establish ground-truth engine engagement states.


[ Step 2: Engine On/Off State Classification (mdl_engine) ]

At each time step t_k, the state vector X_eng(k) = [P_dem(k), v(k), SOC(k)] is passed to 
mdl_engine:

  - If mdl_engine predicts OFF OR P_dem(k) <= 0.1 kW, the controller enforces Pure EV Mode 
    (u_opt(k) = 0), completely eliminating engine idling and low-load fuel enrichment.


[ Step 3: Constrained Grid-Search Optimization (mdl_fuel & mdl_batt) ]

When mdl_engine predicts ON, the optimizer evaluates N = 21 candidate power split ratios 
discretized uniformly across [0, 1]:

    u_cand = [0.00, 0.05, 0.10, 0.15, ..., 0.95, 1.00]

  1. Forms candidate feature vectors: X_cand(i) = [P_dem(k), v(k), SOC(k), u_cand(i)].
  2. Queries surrogate models in vectorized batch mode to obtain predicted fuel rate 
     m_dot_fuel(u_cand) and battery power P_batt(u_cand).
  3. Selects u_opt(k) by minimizing the penalized fuel objective function:

         J(u)     = m_dot_fuel(u) + lambda_batt * max(0, P_batt(u) - P_batt_thresh)
         u_opt(k) = argmin J(u)   for u in u_cand

     Where:
       - lambda_batt   = 0.08 g/(s*kW)  (soft penalty weight)
       - P_batt_thresh = 45.0 kW        (battery discharge thermal/C-rate threshold)


[ Step 4: Cumulative Fuel Integration ]

Total fuel consumed over the 539-step drive cycle (dt = 0.1 s) is integrated for both controllers:

    M_fuel_OEM       = sum( m_dot_fuel_OEM(k) * dt )     = 13.95 g
    M_fuel_opt       = sum( m_dot_fuel(u_opt(k)) * dt )  = 13.24 g
    Fuel_Savings (%) = ((13.95 - 13.24) / 13.95) * 100   = +5.09%


----------------------------------------------------------------------------------------------------
7. SETUP & EXECUTION GUIDE
----------------------------------------------------------------------------------------------------

Prerequisites:
  - MATLAB (R2021a or newer recommended)
  - Statistics and Machine Learning Toolbox (for executing .predictFcn() on .mat models)

Execution Steps:
  1. Place main_optimization.m, mdl_engine.mat, mdl_fuel.mat, mdl_batt.mat, and 
     _MConverter.eu_62105023 Test Data.csv into your active MATLAB working directory.
  2. Verify the dataset path in main_optimization.m:
     filePath = fullfile(pwd, '_MConverter.eu_62105023 Test Data.csv');
  3. Run the script from the MATLAB Command Window:
     run('main_optimization.m')


----------------------------------------------------------------------------------------------------
8. COMMAND WINDOW OUTPUT
----------------------------------------------------------------------------------------------------

Running the optimization loop across the 539 time steps produces the following console output:

    Running optimization loop across 539 time steps...

    ==========================================
    OPTIMIZATION SUMMARY:
    Total OEM Fuel Consumption:       13.95 g
    Total Optimized Fuel Consumption: 13.24 g
    Estimated Fuel Savings:           5.09%
    ==========================================


----------------------------------------------------------------------------------------------------
9. GRAPHICAL RESULTS & DIAGNOSTIC ANALYSIS (op.pdf)
----------------------------------------------------------------------------------------------------

The script generates a 4-panel diagnostic figure (op.pdf) comparing vehicle kinematics, 
speed-based power allocation, transient power splits, and cumulative fuel consumption:

| Panel Position | Plot Title                             | Engineering Interpretation                                 |
| :------------- | :------------------------------------- | :--------------------------------------------------------- |
| Top-Left       | Drive Cycle Profile                    | Vehicle ramps from 0 kph (t = 5 s) to ~89 kph cruise       |
|                |                                        | (t = 25-34 s). Power demand peaks at ~24.1 kW during peak  |
|                |                                        | acceleration before settling at ~4.5 kW during cruise.     |
| Top-Right      | Engine & Battery Power Usage vs. Speed | Below ~27.5 kph, P_ICE = 0 kW (100% EV launch). Above      |
|                |                                        | 30 kph, engine power ramps smoothly to ~2.3 kW while       |
|                |                                        | battery power scales toward its ~49.5 kW ceiling.          |
| Bottom-Left    | Dynamic Power Split Allocation         | Shows transient load leveling between t = 10 s and 26 s.   |
|                |                                        | The battery absorbs rapid power surges while the ICE       |
|                |                                        | tracks a smooth, low-variance efficiency trajectory.       |
| Bottom-Right   | Cumulative Fuel Consumption & Savings  | Both curves stay at 0 g during EV launch (t < 10 s). Once  |
|                |                                        | engaged, the optimized curve stays consistently below the  |
|                |                                        | OEM baseline, locking in +0.71 g (+5.09%) fuel saved.      |


----------------------------------------------------------------------------------------------------
10. ADVANTAGES OF THE PROPOSED APPROACH
----------------------------------------------------------------------------------------------------

  1. Significant Fuel Economy Gains (+5.09%):
     Eliminates inefficient low-speed ICE idling and shifts engine operation toward optimal BSFC 
     zones without requiring hardware modifications.

  2. Real-Time Computational Speed:
     Evaluating 21 candidate splits via vectorized ML inference takes sub-millisecond execution 
     time per step, making it vastly faster than Dynamic Programming (DP) or nonlinear MPC.

  3. Built-In Battery Health & Thermal Protection:
     The soft penalty (lambda_batt = 0.08 above 45 kW) actively prevents excessive C-rate discharge 
     spikes, reducing lithium-ion cell heating and capacity fade.

  4. Data-Driven Adaptability:
     Surrogate models (mdl_engine, mdl_fuel, mdl_batt) capture nonlinear powertrain losses 
     directly from empirical vehicle telemetry without needing complex analytical engine maps.

  5. Modular Architecture:
     Individual surrogate models can be retrained or swapped independently when upgrading battery 
     chemistry, engine calibration, or vehicle mass.


----------------------------------------------------------------------------------------------------
11. DISADVANTAGES & CURRENT LIMITATIONS
----------------------------------------------------------------------------------------------------

  1. Open-Loop SOC Dynamics:
     In the current simulation loop, SOC(k) is read directly from the test dataset rather than 
     updated dynamically via a closed-loop Coulomb-counting battery state equation:
     SOC(k+1) = SOC(k) - (I_batt * dt) / Q_nom.

  2. Single Drive-Cycle Validation:
     Performance has been benchmarked on a single 539-step acceleration-and-cruise profile; 
     generalization across diverse cycles (WLTP, UDDS, US06, HWFET) requires broader testing.

  3. No Explicit Charge-Sustaining Penalty:
     While battery power spikes are penalized above 45 kW, there is no explicit terminal SOC 
     target (SOC_final == SOC_initial) enforcing strict charge sustainability over long trips.

  4. Discretization Resolution (N = 21):
     Grid search with a 0.05 step size introduces minor quantization compared to continuous 
     gradient-based solvers, though 0.05 provides a strong speed-accuracy trade-off.

  5. Extrapolation Risk:
     Like all supervised ML models, predictions from mdl_fuel and mdl_batt may lose accuracy if 
     deployed outside the speed, torque, or temperature boundaries of the training dataset.


----------------------------------------------------------------------------------------------------
12. FUTURE SCOPE & ROADMAP
----------------------------------------------------------------------------------------------------

  - Closed-Loop Electro-Thermal Battery Plant:
    Couple mdl_batt with an internal resistance equivalent-circuit model (ECM) to update 
    SOC(k+1) and cell temperature T_batt(k+1) dynamically at every time step.

  - Adaptive Equivalent Consumption Minimization Strategy (A-ECMS):
    Introduce an adaptive equivalence factor s(SOC) that dynamically adjusts battery usage cost 
    based on SOC deviation from a target setpoint (e.g., 60% SOC).

  - Multi-Cycle Generalization & Benchmarking:
    Evaluate and tune the controller across standard regulatory drive cycles (WLTC, FTP-75, US06) 
    and compare results against a global Dynamic Programming (DP) theoretical upper bound.

  - Regenerative Braking Optimization:
    Extend the negative-demand region (P_dem < 0) to optimize regenerative torque blending between 
    the electric motor and mechanical friction brakes.

  - Embedded C-Code Generation & HIL Testing:
    Use MATLAB Coder to auto-generate MISRA-compliant C code from main_optimization.m and deploy 
    it onto a real-time target (dSPACE SCALEXIO or Speedgoat) for Hardware-in-the-Loop testing.
