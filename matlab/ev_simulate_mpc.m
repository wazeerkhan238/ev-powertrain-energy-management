function [T, nfail] = ev_simulate_mpc(P, t, vref, regen_frac)
%EV_SIMULATE_MPC Receding-horizon MPC solved exactly with quadprog.
% Same cost and constraints as solve_mpc_acceleration() in the Python model.
M = P.mpc;
if nargin < 4
    regen_frac = M.regen;
end
dt = median(diff(t));
n = numel(t);
N = M.N;
S = tril(ones(N)) * dt;
D = eye(N);
for r = 2:N
    D(r, r - 1) = -1.0;
end
Q = M.wv * (S' * S) + M.wa * eye(N) + M.wda * (D' * D);
H = 2.0 * Q;
H = 0.5 * (H + H');
lb = -M.dmax * ones(N, 1);
ub = M.amax * ones(N, 1);
opts = optimoptions('quadprog', 'Display', 'off');

s = struct('v', 0.0, 'dist', 0.0, 'soc', P.bat.soc0, 'vp', 0.0);
a_prev = 0.0;
nfail = 0;
R = zeros(n, 11);
for k = 1:n
    idx = (k + 1):min(n, k + N);
    ref = vref(idx);
    ref = ref(:);
    if isempty(ref)
        ref = s.v;
    end
    if numel(ref) < N
        ref = [ref; repmat(ref(end), N - numel(ref), 1)];
    end
    d_target = zeros(N, 1);
    d_target(1) = a_prev;
    e_coef = P.veh.mass * max(ref, 0.1) * dt / 3600.0;
    f = 2.0 * M.wv * S' * (s.v * ones(N, 1) - ref) - 2.0 * M.wda * D' * d_target + M.wE * e_coef;
    vmax = max(max(ref) + M.margin, s.v + 1.0);
    A = [S; -S];
    b = [(vmax - s.v) * ones(N, 1); s.v * ones(N, 1)];
    [a_plan, ~, flag] = quadprog(H, f, A, b, [], [], lb, ub, [], opts);
    if isempty(a_plan) || flag <= 0
        nfail = nfail + 1;
        a_cmd = min(max(0.8 * (ref(1) - s.v), -M.dmax), M.amax);
    else
        a_cmd = a_plan(1);
    end
    a_prev = a_cmd;
    [s, R(k, :)] = ev_plant_step(P, s, a_cmd, regen_frac, dt);
end
T = ev_records_to_table(t, vref, R);
end
