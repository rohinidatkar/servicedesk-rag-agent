"""Generate a synthetic IT service-desk ticket dataset (reproducible).

The data is SYNTHETIC. It mimics the shape of a real service-desk export so the
project can be shared publicly without exposing any real records.
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)
N = 5000

priorities = ["P1-Critical", "P2-High", "P3-Medium", "P4-Low"]
p_prob = [0.04, 0.16, 0.50, 0.30]
sla_target = {"P1-Critical": 4, "P2-High": 8, "P3-Medium": 24, "P4-Low": 72}
# mean resolution time as a fraction of target (lower = healthier)
mean_frac = {"P1-Critical": 0.75, "P2-High": 0.70, "P3-Medium": 0.60, "P4-Low": 0.55}

groups = ["Service Desk L1", "Network Team", "Application Support", "Database Team", "Security Team"]
g_prob = [0.38, 0.15, 0.25, 0.12, 0.10]
group_penalty = {"Service Desk L1": 0.9, "Network Team": 1.0, "Application Support": 1.15,
                 "Database Team": 1.25, "Security Team": 1.05}

channels = ["Email", "Phone", "Portal", "Chat"]
c_prob = [0.30, 0.25, 0.30, 0.15]

categories = ["Password Reset", "VPN Issue", "Software Install", "Application Error",
              "Database Performance", "Phishing Report", "Network Outage", "Hardware Fault"]
cat_group = {"Password Reset": "Service Desk L1", "VPN Issue": "Network Team",
             "Software Install": "Service Desk L1", "Application Error": "Application Support",
             "Database Performance": "Database Team", "Phishing Report": "Security Team",
             "Network Outage": "Network Team", "Hardware Fault": "Service Desk L1"}
cat_prob = [0.22, 0.14, 0.14, 0.18, 0.07, 0.08, 0.07, 0.10]
impacts = ["Low", "Medium", "High"]

cat = RNG.choice(categories, N, p=cat_prob)
# 75% of tickets land with the correct team, 25% are mis-routed to a random team
group = np.array([cat_group[c] if RNG.random() < 0.75 else RNG.choice(groups, p=g_prob) for c in cat])
prio = RNG.choice(priorities, N, p=p_prob)
channel = RNG.choice(channels, N, p=c_prob)
impact = RNG.choice(impacts, N, p=[0.45, 0.40, 0.15])
opened = pd.Timestamp("2025-01-01") + pd.to_timedelta(RNG.integers(0, 365 * 24 * 60, N), unit="m")

target = np.array([sla_target[p] for p in prio], dtype=float)
frac = np.array([mean_frac[p] for p in prio])
pen = np.array([group_penalty[g] for g in group])
misrouted = np.array([cat_group[c] != g for c, g in zip(cat, group)])
pen = pen * np.where(misrouted, 1.35, 1.0)          # mis-routing slows resolution
resolution = RNG.lognormal(np.log(target * frac * pen), 0.45)

df = pd.DataFrame({
    "ticket_id": [f"INC{100000 + i}" for i in range(N)],
    "opened_at": opened,
    "priority": prio,
    "impact": impact,
    "category": cat,
    "assignment_group": group,
    "channel": channel,
    "sla_target_hours": target,
    "resolution_hours": resolution.round(2),
})
df["sla_met"] = df["resolution_hours"] <= df["sla_target_hours"]
df["misrouted"] = misrouted
df = df.sort_values("opened_at").reset_index(drop=True)
df.to_csv("data/service_records.csv", index=False)
print(f"Wrote data/service_records.csv  rows={len(df)}  SLA met={df.sla_met.mean():.1%}")
