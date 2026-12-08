function P = ev_params()
%EV_PARAMS Same parameters as ev_powertrain.py.

% Vehicle
P.veh.mass = 1650.0;          % kg
P.veh.Cd = 0.29;
P.veh.A = 2.20;               % m^2
P.veh.Crr = 0.011;
P.veh.rho = 1.225;            % kg/m^3
P.veh.g = 9.81;               % m/s^2
P.veh.rw = 0.31;              % m
P.veh.gear = 9.10;
P.veh.eta_dt = 0.96;
P.veh.Pmax = 150e3;           % W
P.veh.Tmax = 320.0;           % N m
P.veh.Pregen = 60e3;          % W
P.veh.Tregen = 220.0;         % N m
P.veh.aux = 800.0;            % W

% Battery (first-order Thevenin)
P.bat.E = 60e3;               % Wh
P.bat.Vnom = 360.0;           % V
P.bat.R0 = 0.040;             % ohm
P.bat.R1 = 0.015;             % ohm
P.bat.C1 = 2400.0;            % F
P.bat.eta_c = 0.995;
P.bat.soc0 = 0.80;
P.bat.socmin = 0.10;
P.bat.socmax = 0.95;
P.bat.capAh = P.bat.E / P.bat.Vnom;

% PID controllers
P.normal = struct('name', 'Normal Driving', 'kp', 0.62, 'ki', 0.045, 'kd', 0.030, ...
    'amax', 2.30, 'dmax', 3.20, 'regen', 0.45);
P.eco = struct('name', 'Rule-Based Eco Driving', 'kp', 0.55, 'ki', 0.040, 'kd', 0.035, ...
    'amax', 1.55, 'dmax', 2.70, 'regen', 0.85);

% MPC
P.mpc = struct('name', 'Energy-Aware MPC', 'N', 10, 'wv', 12.0, 'wa', 0.18, 'wda', 2.0, ...
    'wE', 1.0, 'amax', 1.55, 'dmax', 2.70, 'regen', 0.90, 'margin', 8.0);

% Motor/inverter efficiency map (rows = speed, columns = torque)
P.map.speed_rpm = [0 1500 3000 5000 7000 9000 11000 13000 15000];
P.map.torque_nm = [0 40 80 120 180 240 320];
sn = P.map.speed_rpm(:) / P.map.speed_rpm(end);
tn = P.map.torque_nm(:)' / P.map.torque_nm(end);
eff = 0.955 - 0.060 * (sn - 0.48).^2 - 0.075 * (tn - 0.52).^2 ...
    - 0.080 * exp(-P.map.torque_nm(:)' / 35.0);
P.map.eff = min(max(eff, 0.78), 0.96);
end
