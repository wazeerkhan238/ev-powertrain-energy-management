function T = ev_simulate_pid(P, t, vref, C, regen_frac)
%EV_SIMULATE_PID Closed-loop PID speed control on the nonlinear plant.
if nargin < 5
    regen_frac = C.regen;
end
dt = median(diff(t));
n = numel(t);
s = struct('v', 0.0, 'dist', 0.0, 'soc', P.bat.soc0, 'vp', 0.0);
integ = 0.0; prev = 0.0;
R = zeros(n, 11);
for k = 1:n
    err = vref(k) - s.v;
    integ = min(max(integ + err * dt, -30.0), 30.0);
    if k == 1
        deriv = 0.0;
    else
        deriv = (err - prev) / dt;
    end
    prev = err;
    a_cmd = C.kp * err + C.ki * integ + C.kd * deriv;
    a_cmd = min(max(a_cmd, -C.dmax), C.amax);
    [s, R(k, :)] = ev_plant_step(P, s, a_cmd, regen_frac, dt);
end
T = ev_records_to_table(t, vref, R);
end
