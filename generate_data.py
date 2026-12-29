"""Step 1: create synthetic OPD data (90 working days, Mon-Sat, 09:00-17:00)."""
from collections import deque
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)  # same data on every run
ARRIVALS = {9: 18, 10: 26, 11: 25, 12: 18, 13: 10, 14: 15, 15: 16, 16: 10}  # patients/hour
MEAN_SERVICE = 10  # minutes


def simulate_day(date):
    day_factor = 1.15 if date.dayofweek == 0 else 1.0  # busier Mondays
    absent = int(rng.random() < 0.1)                   # sometimes one staff is away
    arrivals = []
    for hour, rate in ARRIVALS.items():
        n = rng.poisson(rate * day_factor)
        arrivals += list((hour - 9) * 60 + rng.integers(0, 60, n))
    arrivals.sort()

    rows, queue, busy_until, i, minute = [], deque(), [], 0, 0
    while i < len(arrivals) or queue:  # continue until everyone is seen
        staff = (4 if minute < 240 else 3) - absent
        busy_until = [t for t in busy_until if t > minute]
        while i < len(arrivals) and arrivals[i] <= minute:
            row = {
                "arrival_time": date + pd.Timedelta(minutes=540 + int(arrivals[i])),
                "queue_length": len(queue),
                "in_service": len(busy_until),
                "staff_available": staff,
            }
            queue.append((arrivals[i], row))
            i += 1
        while queue and len(busy_until) < staff:
            arrived, row = queue.popleft()
            service = max(3, round(rng.gamma(4, MEAN_SERVICE / 4)))
            busy_until.append(minute + service)
            row["service_time_min"] = service
            row["waiting_time_min"] = int(minute - arrived)
            rows.append(row)
        minute += 1
    return rows


dates = pd.bdate_range("2026-01-05", periods=90, freq="C", weekmask="Mon Tue Wed Thu Fri Sat")
df = pd.DataFrame([r for d in dates for r in simulate_day(d)])
df.to_csv("opd_data.csv", index=False)

print(df.shape)
print(df.groupby(df.arrival_time.dt.hour)["waiting_time_min"].mean().round(1))
print("Max wait:", df.waiting_time_min.max())
