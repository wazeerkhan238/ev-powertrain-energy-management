%RUN_EV_CROSSCHECK  MATLAB cross-check of the EV powertrain model.
%
% Run in MATLAB Online from inside the matlab/ folder of the project:
%     >> run_ev_crosscheck
% Needs base MATLAB. The MPC part also needs the Optimization Toolbox
% (quadprog); without it the PID part still runs.
% Results are written to ../matlab_results/. Then run, in Colab or locally:
%     python compare_matlab_python.py

clear; clc;
here = fileparts(mfilename('fullpath'));
if isempty(here)
    here = pwd;
end
dataDir = fullfile(here, '..', 'data');
outDir = fullfile(here, '..', 'matlab_results');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

P = ev_params();
cycles = {'UDDS', fullfile(dataDir, 'udds.csv'); ...
          'WLTC Class 3b', fullfile(dataDir, 'wltc_class3b.csv')};
hasQP = exist('quadprog', 'file') == 2 || exist('quadprog', 'file') == 6;
if ~hasQP
    warning('quadprog not found: MPC runs are skipped (Optimization Toolbox needed).');
end

rows = cell(0, 12);
fprintf('MATLAB %s\n', version);
for c = 1:size(cycles, 1)
    raw = readtable(cycles{c, 2});
    [t, ia] = unique(raw.time_s, 'stable');
    kph = raw.target_speed_kph(ia);
    [t, order] = sort(t);
    vref = kph(order) / 3.6;
    name = cycles{c, 1};
    safeName = lower(regexprep(name, '[^A-Za-z0-9]+', '_'));

    for alloc = [0.45 0.85 0.90]
        for C = {P.normal, P.eco}
            ctrl = C{1};
            tic; T = ev_simulate_pid(P, t, vref, ctrl, alloc); el = toc;
            m = ev_metrics(T);
            rows(end + 1, :) = {name, ctrl.name, alloc, m.distance_km, m.consumed_energy_wh, ...
                m.regenerated_energy_wh, m.net_energy_wh, m.specific_energy_wh_km, ...
                m.final_soc_percent, m.speed_tracking_rmse_kmh, 0, el}; %#ok<SAGROW>
            if abs(alloc - ctrl.regen) < 1e-9
                writetable(T, fullfile(outDir, sprintf('%s_%s_timeseries.csv', safeName, ...
                    lower(regexprep(ctrl.name, '[^A-Za-z0-9]+', '_')))));
            end
            fprintf('%-14s %-24s regen %.2f  net %8.2f Wh  RMSE %.3f km/h\n', name, ctrl.name, ...
                alloc, m.net_energy_wh, m.speed_tracking_rmse_kmh);
        end
        if hasQP
            tic; [T, nfail] = ev_simulate_mpc(P, t, vref, alloc); el = toc;
            m = ev_metrics(T);
            rows(end + 1, :) = {name, P.mpc.name, alloc, m.distance_km, m.consumed_energy_wh, ...
                m.regenerated_energy_wh, m.net_energy_wh, m.specific_energy_wh_km, ...
                m.final_soc_percent, m.speed_tracking_rmse_kmh, nfail, el}; %#ok<SAGROW>
            if abs(alloc - P.mpc.regen) < 1e-9
                writetable(T, fullfile(outDir, sprintf('%s_energy_aware_mpc_timeseries.csv', safeName)));
            end
            fprintf('%-14s %-24s regen %.2f  net %8.2f Wh  RMSE %.3f km/h  QP failures %d\n', ...
                name, P.mpc.name, alloc, m.net_energy_wh, m.speed_tracking_rmse_kmh, nfail);
        end
    end
end

R = cell2table(rows, 'VariableNames', {'cycle', 'controller', 'regen_allocation', 'distance_km', ...
    'consumed_energy_wh', 'regenerated_energy_wh', 'net_energy_wh', 'specific_energy_wh_km', ...
    'final_soc_percent', 'speed_tracking_rmse_kmh', 'qp_failures', 'runtime_s'});
writetable(R, fullfile(outDir, 'matlab_controller_metrics.csv'));
fid = fopen(fullfile(outDir, 'matlab_version.txt'), 'w');
fprintf(fid, 'MATLAB %s\nquadprog available: %d\nRun date: %s\n', version, hasQP, char(datetime('now')));
fclose(fid);
fprintf('\nDone. Results in %s\nNext: python compare_matlab_python.py\n', outDir);
