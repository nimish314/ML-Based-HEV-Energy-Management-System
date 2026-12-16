%% PHASE 1: Data Loading & Feature Preparation
clear; clc; close all;

% 1. Load dataset CSV file
filename = fullfile(pwd, '_MConverter.eu_62105023 Test Data.csv');
data = readtable(filename);

% 2. Extract base signals & time sampling (10 Hz)
t_s = data.Time_s_;
dt  = 0.1;

v_mps      = data.vehicle_speed_CAN2__kph / 3.6; % Convert km/h to m/s
driveTq    = data.Drive_Torq_CAN4__Nm;
SOC_pct    = data.HVBatt_SOC_BECM_per_;
n_eng      = data.Eng_spd_ECU_rpm_;
T_eng      = data.Eng_torque_actual_ECM_Nm_;
m_fuel_gps = data.eng_fuel_rate_ECU__gps;
Pbatt_kW   = data.HVBatt_Power_Hioki_P1_kW_;

% 3. Calculate Engine Power & Power Demand
Pice_kW = (n_eng .* T_eng .* (2*pi/60)) / 1000;
Pdem_kW = (v_mps .* driveTq) / 1000;

% 4. Calculate actual engine split ratio u = P_ice / (P_ice + P_batt)
P_tot = Pice_kW + Pbatt_kW;
u_actual = zeros(size(P_tot));
valid_idx = P_tot > 0.1;
u_actual(valid_idx) = Pice_kW(valid_idx) ./ P_tot(valid_idx);
u_actual = min(max(u_actual, 0), 1);

% 5. Create Engine ON/OFF categorical variable for classification
Engine_ON = categorical(Pice_kW > 0.5, [false, true], {'OFF', 'ON'});

% 6. Save clean table D into MATLAB Workspace
D = table(t_s, v_mps, SOC_pct, Pdem_kW, u_actual, Pice_kW, Pbatt_kW, m_fuel_gps, Engine_ON, ...
    'VariableNames', {'t_s', 'v_mps', 'SOC_pct', 'Pdem_kW', 'u', 'Pice_kW', 'Pbatt_kW', 'eng_fuel_rate_ECU__gps', 'Engine_ON'});

disp('Phase 1 Complete: Table D is ready in your Workspace!');


%mdl_engine = trainedModel;

clc; clear; close all;

%% 1. LOAD DATASET
filePath = fullfile('D:\Soham files\SOHAM CLG\mlproj', '_MConverter.eu_62105023 Test Data.csv');
tbl = readtable(filePath, 'VariableNamingRule', 'preserve');

%% 2. LOAD PRE-TRAINED MODELS DIRECTLY
load('mdl_engine.mat');
load('mdl_fuel.mat');
load('mdl_batt.mat');

%% 3. EXTRACT COLUMNS & ALIGN VECTORS
t_s     = double(tbl.("Time[s]"));                     t_s = t_s(:);
v_kph   = double(tbl.("vehicle_speed_CAN2__kph"));     v_kph = v_kph(:);
v_mps   = v_kph / 3.6;
driveTq = double(tbl.("Drive_Torq_CAN4__Nm"));         driveTq = driveTq(:);
soc     = double(tbl.("HVBatt_SOC_BECM_CAN3__per"));   soc = soc(:);
m_fuel  = double(tbl.("eng_fuel_rate_ECU_CAN2__gps")); m_fuel = m_fuel(:);
p_batt  = double(tbl.("HVBatt_Power_Hioki_P1[kW]"));  p_batt = p_batt(:);
eng_spd = double(tbl.("Eng_spd_CAN4__rpm"));           eng_spd = eng_spd(:);
eng_tq  = double(tbl.("Eng_torque_actual_CAN2__Nm"));  eng_tq = eng_tq(:);

N = length(t_s);

%% 4. CALCULATE POWER DEMAND & OEM CONTROL SHARE
Pdem     = max(0, (v_mps .* driveTq) / 1000);
Pice_oem = max(0, (eng_spd .* eng_tq * 2 * pi / 60) / 1000);

u_oem = zeros(N, 1);
active_mask = (Pdem > 0.1);
u_oem(active_mask) = min(1, max(0, Pice_oem(active_mask) ./ Pdem(active_mask)));

%% 5. OPTIMIZATION LOOP FOR OPTIMAL CONTROL SHARE (u_opt)
u_grid = 0:0.05:1.0;

u_opt      = zeros(N, 1);
Pice_opt   = zeros(N, 1);
Pbatt_opt  = zeros(N, 1);
m_fuel_opt = zeros(N, 1);

fprintf('Running optimization loop across %d time steps...\n', N);

for i = 1:N
    pd = Pdem(i);
    v  = v_mps(i);
    s  = soc(i);
    
    % Predict Engine State (ON/OFF)
    T_chk = table(pd, v, s, 'VariableNames', {'Pdem_kW', 'v_mps', 'SOC_pct'});
    eng_pred = predict(mdl_engine, T_chk);
    
    if iscategorical(eng_pred)
        eng_on = (double(eng_pred) == 2 || char(eng_pred) == '1');
    elseif iscell(eng_pred)
        eng_on = strcmp(eng_pred{1}, '1') || strcmp(eng_pred{1}, 'ON');
    else
        eng_on = (eng_pred == 1);
    end
    
    if ~eng_on || pd <= 0.1
        % EV Mode or Stationary
        u_opt(i)      = 0;
        Pice_opt(i)   = 0;
        Pbatt_opt(i)  = pd;
        m_fuel_opt(i) = 0;
    else
        % Search optimal split ratio u
        best_cost = Inf;
        best_u    = u_oem(i);
        best_f    = m_fuel(i);
        best_pb   = pd * (1 - best_u);
        
        for u_cand = u_grid
            T_cand = table(pd, u_cand, s, v, 'VariableNames', {'Pdem_kW', 'u_oem', 'SOC_pct', 'v_mps'});
            
            f_pred  = double(predict(mdl_fuel, T_cand));
            pb_pred = double(predict(mdl_batt, T_cand));
            
            cost = f_pred + max(0, pb_pred - 45) * 0.08;
            
            if cost < best_cost
                best_cost = cost;
                best_u    = u_cand;
                best_f    = max(0, f_pred);
                best_pb   = pb_pred;
            end
        end
        
        u_opt(i)      = best_u;
        Pice_opt(i)   = best_u * pd;
        Pbatt_opt(i)  = best_pb;
        m_fuel_opt(i) = best_f;
    end
end

%% 6. FUEL CONSUMPTION & SAVINGS SUMMARY
dt = [diff(t_s); mean(diff(t_s))];
total_fuel_oem = sum(m_fuel .* dt);
total_fuel_opt = sum(m_fuel_opt .* dt);
fuel_savings_pct = (total_fuel_oem - total_fuel_opt) / total_fuel_oem * 100;

fprintf('\n==========================================\n');
fprintf('OPTIMIZATION SUMMARY:\n');
fprintf('Total OEM Fuel Consumption:       %.2f g\n', total_fuel_oem);
fprintf('Total Optimized Fuel Consumption: %.2f g\n', total_fuel_opt);
fprintf('Estimated Fuel Savings:           %.2f%%\n', fuel_savings_pct);
fprintf('==========================================\n');

%% 7. BIN DATA FOR SPEED-BASED POWER ALLOCATION (SUBPLOT 2)
speed_edges = 0:5:90;
speed_centers = (speed_edges(1:end-1) + speed_edges(2:end)) / 2;
p_ice_bin  = zeros(length(speed_centers), 1);
p_batt_bin = zeros(length(speed_centers), 1);

for k = 1:length(speed_centers)
    idx = (v_kph >= speed_edges(k)) & (v_kph < speed_edges(k+1));
    if any(idx)
        p_ice_bin(k)  = mean(Pice_opt(idx));
        p_batt_bin(k) = mean(Pbatt_opt(idx));
    end
end

%% 8. HIGH-CONTRAST COLORFUL PLOTS
figure('Name', 'HEV Power Split Optimization Analysis', 'Color', 'w', 'Position', [80, 80, 1300, 850]);

% Custom High-Contrast Color Palette
c_blue   = [0.00, 0.45, 0.74];
c_red    = [0.85, 0.33, 0.10];
c_green  = [0.10, 0.60, 0.20];
c_purple = [0.49, 0.18, 0.56];
c_dark   = [0.15, 0.15, 0.15];

% -------------------------------------------------------------------------
% Drive Cycle Profile (Speed & Power Demand vs. Time)
% -------------------------------------------------------------------------
ax1 = subplot(2, 2, 1);
set(ax1, 'Color', 'w', 'XColor', c_dark, 'YColor', c_dark, 'GridColor', [0.85 0.85 0.85]);

yyaxis left
plot(t_s, v_kph, '-', 'Color', c_blue, 'LineWidth', 1.8, 'DisplayName', 'Vehicle Speed (kph)');
ylabel('Vehicle Speed [kph]', 'FontWeight', 'bold', 'Color', c_blue);
ax1.YColor = c_blue;

yyaxis right
plot(t_s, Pdem, '-', 'Color', c_red, 'LineWidth', 1.8, 'DisplayName', 'Power Demand (kW)');
ylabel('Power Demand [kW]', 'FontWeight', 'bold', 'Color', c_red);
ax1.YColor = c_red;

xlabel('Time [s]', 'FontWeight', 'bold', 'Color', c_dark);
title('Drive Cycle Profile', 'FontSize', 12, 'FontWeight', 'bold', 'Color', [0.0 0.2 0.6]);
grid on;

% -------------------------------------------------------------------------
% Dual Y-Axis Engine & Battery Power Usage vs. Speed
% -------------------------------------------------------------------------
ax2 = subplot(2, 2, 2);
set(ax2, 'Color', 'w', 'GridColor', [0.85 0.85 0.85]);

% Left Y-Axis: Battery Power (0 - 80 kW)
yyaxis left
plot(speed_centers, p_batt_bin, '-o', 'Color', c_purple, 'LineWidth', 2.0, ...
    'MarkerSize', 6, 'MarkerFaceColor', c_purple, 'DisplayName', 'Battery Power (P_{batt})');
ylabel('Battery Power [kW]', 'FontWeight', 'bold', 'Color', c_purple);
ax2.YColor = c_purple;

% Right Y-Axis: Engine Power (0 - 6 kW)
yyaxis right
plot(speed_centers, p_ice_bin, '-s', 'Color', c_green, 'LineWidth', 2.0, ...
    'MarkerSize', 6, 'MarkerFaceColor', c_green, 'DisplayName', 'Engine Power (P_{ICE})');
ylabel('Engine Power [kW]', 'FontWeight', 'bold', 'Color', c_green);
ax2.YColor = c_green;

xlabel('Vehicle Speed [kph]', 'FontWeight', 'bold', 'Color', c_dark);
title('Engine & Battery Power Usage vs. Speed', 'FontSize', 12, 'FontWeight', 'bold', 'Color', [0.5 0.0 0.5]);
legend('Location', 'northwest', 'TextColor', c_dark);
grid on;

% -------------------------------------------------------------------------
% Dynamic Power Split Allocation over Time
% -------------------------------------------------------------------------
ax3 = subplot(2, 2, 3);
set(ax3, 'Color', 'w', 'XColor', c_dark, 'YColor', c_dark, 'GridColor', [0.85 0.85 0.85]);
hold on;
plot(t_s, Pdem, 'k--', 'LineWidth', 1.5, 'DisplayName', 'Total Power Demand P_{dem}');
plot(t_s, Pbatt_opt, '-', 'Color', c_purple, 'LineWidth', 1.6, 'DisplayName', 'Battery Power P_{batt}');
plot(t_s, Pice_opt, '-', 'Color', c_green, 'LineWidth', 1.6, 'DisplayName', 'Engine Power P_{ICE}');

xlabel('Time [s]', 'FontWeight', 'bold', 'Color', c_dark);
ylabel('Power Allocation [kW]', 'FontWeight', 'bold', 'Color', c_dark);
title('Dynamic Power Split Allocation over Time', 'FontSize', 12, 'FontWeight', 'bold', 'Color', [0.0 0.5 0.2]);
legend('Location', 'northwest', 'TextColor', c_dark);
grid on;

% -------------------------------------------------------------------------
% Cumulative Fuel Consumption & Saved Fuel
% -------------------------------------------------------------------------
ax4 = subplot(2, 2, 4);
set(ax4, 'Color', 'w', 'XColor', c_dark, 'YColor', c_dark, 'GridColor', [0.85 0.85 0.85]);
hold on;
plot(t_s, cumsum(m_fuel .* dt), '--', 'Color', c_red, 'LineWidth', 1.8, 'DisplayName', 'OEM Fuel (g)');
plot(t_s, cumsum(m_fuel_opt .* dt), '-', 'Color', c_blue, 'LineWidth', 1.8, 'DisplayName', 'Optimized Fuel (g)');
plot(t_s, cumsum((m_fuel - m_fuel_opt) .* dt), ':', 'Color', c_green, 'LineWidth', 2.0, 'DisplayName', 'Cumulative Fuel Saved (g)');

xlabel('Time [s]', 'FontWeight', 'bold', 'Color', c_dark);
ylabel('Fuel Consumption [g]', 'FontWeight', 'bold', 'Color', c_dark);
title('Cumulative Fuel Consumption & Savings', 'FontSize', 12, 'FontWeight', 'bold', 'Color', [0.7 0.2 0.0]);
legend('Location', 'northwest', 'TextColor', c_dark);
grid on;