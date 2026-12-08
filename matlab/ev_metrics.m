function m = ev_metrics(T)
%EV_METRICS Same definitions as calculate_metrics() in the Python model.
dt = median(diff(T.time_s));
Pb = T.battery_power_w;
m.distance_km = T.distance_m(end) / 1000.0;
m.consumed_energy_wh = sum(max(Pb, 0)) * dt / 3600.0;
m.regenerated_energy_wh = -sum(min(Pb, 0)) * dt / 3600.0;
m.net_energy_wh = m.consumed_energy_wh - m.regenerated_energy_wh;
m.specific_energy_wh_km = m.net_energy_wh / max(m.distance_km, 1e-9);
m.final_soc_percent = T.soc(end) * 100.0;
m.speed_tracking_rmse_kmh = sqrt(mean((T.reference_speed_m_s - T.speed_m_s).^2)) * 3.6;
end
