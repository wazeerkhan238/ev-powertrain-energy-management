function [s, rec] = ev_plant_step(P, s, a_cmd, regen_frac, dt)
%EV_PLANT_STEP One time step of the nonlinear plant, identical to the Python model.
% s fields: v (m/s), dist (m), soc (-), vp (V)

v = s.v;
road = P.veh.mass * P.veh.g * P.veh.Crr + 0.5 * P.veh.rho * P.veh.Cd * P.veh.A * v^2;
demand = P.veh.mass * a_cmd + road;

vlim = max(v, 1.0);
trac_lim = min(P.veh.Tmax * P.veh.gear * P.veh.eta_dt / P.veh.rw, P.veh.Pmax / vlim);
regen_lim = min(P.veh.Tregen * P.veh.gear * P.veh.eta_dt / P.veh.rw, P.veh.Pregen / vlim);

trac = 0.0; regen = 0.0; fric = 0.0;
if demand >= 0
    trac = min(demand, trac_lim);
    delivered = trac;
else
    brake = -demand;
    regen = min(brake * regen_frac, regen_lim);
    fric = max(brake - regen, 0.0);
    delivered = -(regen + fric);
end

a = (delivered - road) / P.veh.mass;
v_next = max(0.0, v + a * dt);
v_avg = 0.5 * (v + v_next);
s.dist = s.dist + v_avg * dt;

if trac > 0
    F_motor = trac;
else
    F_motor = -regen;
end
v_eval = max(v_avg, 0.1);
rpm = (v_eval / P.veh.rw) * P.veh.gear * 60.0 / (2.0 * pi);
torque = F_motor * P.veh.rw / (P.veh.gear * P.veh.eta_dt);
eta = motor_efficiency(P, rpm, torque);
P_wheel = F_motor * v_avg;
if P_wheel >= 0
    P_motor = P_wheel / max(eta * P.veh.eta_dt, 1e-6);
else
    P_motor = P_wheel * eta * P.veh.eta_dt;
end
P_req = P_motor + P.veh.aux;

ocv_eff = ocv(s.soc) - s.vp;
P_phys = ocv_eff^2 / (4.0 * P.bat.R0);
P_use = min(P_req, 0.98 * P_phys);
disc = max(ocv_eff^2 - 4.0 * P.bat.R0 * P_use, 1e-9);
I = (ocv_eff - sqrt(disc)) / (2.0 * P.bat.R0);
V_term = ocv(s.soc) - s.vp - I * P.bat.R0;
P_bat = V_term * I;

decay = exp(-dt / (P.bat.R1 * P.bat.C1));
s.vp = decay * s.vp + P.bat.R1 * (1.0 - decay) * I;
if I < 0
    eta_c = P.bat.eta_c;
else
    eta_c = 1.0;
end
s.soc = s.soc - eta_c * I * dt / (P.bat.capAh * 3600.0);
s.soc = min(max(s.soc, P.bat.socmin), P.bat.socmax);

rec = [v, a, s.dist, trac, regen, fric, eta, P_bat, I, V_term, s.soc];
s.v = v_next;
end


function e = motor_efficiency(P, rpm, torque)
sp = min(max(abs(rpm), P.map.speed_rpm(1)), P.map.speed_rpm(end));
tq = min(max(abs(torque), P.map.torque_nm(1)), P.map.torque_nm(end));
e = interp2(P.map.torque_nm, P.map.speed_rpm, P.map.eff, tq, sp, 'linear');
end


function u = ocv(soc)
s = min(max(soc, 0.0), 1.0);
u = 320.0 + 80.0 * s + 5.0 * tanh(8.0 * (s - 0.5));
end
