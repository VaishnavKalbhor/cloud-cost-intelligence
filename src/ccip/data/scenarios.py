"""Controlled workload scenarios layered on top of the reference generator.

* reference: the original MVP generator, unchanged (kept for comparison with Phase 1 results)
* A stable:  same structure, half the noise
* B variable: service-specific weekly profiles, imperfect seasonality, persistent (AR(1))
              service-level noise, random unlabelled workload regime changes, more noise
* C structural: new service mid-way, permanent level shifts, growth-rate change, weekend
              behaviour change, EC2 -> EKS migration (all labelled as *legitimate* changes)
* D anomalies: typed spending anomalies (spike, sustained, accidental provisioning, drop),
              legitimate credits and a legitimate level shift, plus data-quality events
              (missing records, duplicate ingestion, late-arriving records)

Every scenario-specific random draw uses its own generator seeded from (seed, scenario) so
the reference stream - and therefore the reference dataset - is untouched.

Ground truth goes to an `events` table with a `category` column:
spending_anomaly | legitimate_change | data_quality. Model code never reads it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ScenarioConfig:
    name: str
    noise_scale: float = 1.0
    n_reference_anomalies: int = 14  # original 1-3 day spikes (reference process)
    service_specific_patterns: bool = False
    ar1_sigma: float = 0.0
    ar1_phi: float = 0.0
    n_regime_changes_per_service: int = 0
    structural_changes: bool = False
    typed_anomalies: bool = False
    data_quality_events: bool = False


SCENARIOS = {
    "reference": ScenarioConfig("reference"),
    "A_stable": ScenarioConfig("A_stable", noise_scale=0.5, n_reference_anomalies=8),
    "B_variable": ScenarioConfig(
        "B_variable",
        noise_scale=2.0,
        n_reference_anomalies=8,
        service_specific_patterns=True,
        ar1_sigma=0.06,
        ar1_phi=0.7,
        n_regime_changes_per_service=3,
    ),  # fmt: skip
    "C_structural": ScenarioConfig(
        "C_structural", n_reference_anomalies=8, structural_changes=True
    ),
    "D_anomalies": ScenarioConfig(
        "D_anomalies", n_reference_anomalies=0, typed_anomalies=True, data_quality_events=True
    ),
}
SCENARIO_IDS = {name: i for i, name in enumerate(SCENARIOS)}


def scenario_rng(seed: int, scenario: str) -> np.random.Generator:
    return np.random.default_rng([seed, 7919, SCENARIO_IDS[scenario]])


def _event(
    category,
    etype,
    start,
    end,
    service,
    resource_id=None,
    department=None,
    magnitude=None,
    description="",
):
    return {
        "category": category,
        "type": etype,
        "start_date": pd.Timestamp(start).date().isoformat(),
        "end_date": pd.Timestamp(end).date().isoformat(),
        "service_name": service,
        "resource_id": resource_id,
        "department": department,
        "magnitude_per_day": None if magnitude is None else round(float(magnitude), 2),
        "description": description,
    }


# --------------------------------------------------------------------------- B: variable workload
def apply_variable_workload(cost: np.ndarray, resources: pd.DataFrame, dates: pd.DatetimeIndex,
                            cfg: ScenarioConfig, rng: np.random.Generator) -> None:  # fmt: skip
    """In-place multiplicative changes per *service* (not per resource)."""
    n_days = len(dates)
    dow = np.asarray(dates.dayofweek)
    week = np.asarray((dates - dates[0]).days // 7)
    for svc in resources["service_name"].unique():
        rows = np.flatnonzero(resources["service_name"].to_numpy() == svc)
        mult = np.ones(n_days)
        if cfg.service_specific_patterns:
            profile = rng.normal(1.0, 0.12, 7).clip(0.6, 1.4)  # own weekly shape
            jitter = rng.normal(1.0, 0.08, week.max() + 1)  # imperfect: weekly amplitude varies
            mult *= 1 + (profile[dow] - 1) * jitter[week]
        if cfg.ar1_sigma > 0:  # persistent service-level deviations
            e = rng.normal(0, cfg.ar1_sigma, n_days)
            ar = np.zeros(n_days)
            for t in range(1, n_days):
                ar[t] = cfg.ar1_phi * ar[t - 1] + e[t]
            mult *= np.exp(ar)
        for _ in range(cfg.n_regime_changes_per_service):  # temporary workload changes (unlabelled)
            start = int(rng.integers(0, n_days - 14))
            length = int(rng.integers(14, 61))
            mult[start : start + length] *= rng.uniform(0.7, 1.4)
        cost[rows] *= mult


# --------------------------------------------------------------------------- C: structural change
def apply_structural_changes(cost: np.ndarray, resources: pd.DataFrame, dates: pd.DatetimeIndex,
                             rng: np.random.Generator) -> list[dict]:  # fmt: skip
    """In-place structural changes; returns legitimate_change events. New-service resources are
    created by the caller (see `new_service_resources`)."""
    n_days = len(dates)
    events = []
    svc = resources["service_name"].to_numpy()
    env = resources["environment"].to_numpy()

    # 1) permanent level shifts: one increase, one decrease (e.g. new feature vs optimisation)
    for direction in ("increase", "decrease"):
        target = rng.choice(["Amazon EC2", "Amazon RDS", "Amazon S3", "AWS Lambda"])
        day = int(rng.integers(int(0.3 * n_days), int(0.85 * n_days)))
        factor = rng.uniform(1.25, 1.6) if direction == "increase" else rng.uniform(0.6, 0.8)
        rows = np.flatnonzero((svc == target) & (env == "prod"))
        delta = cost[rows, day - 7 : day].sum(axis=0).mean() * (factor - 1)
        cost[rows, day:] *= factor
        events.append(_event("legitimate_change", f"level_shift_{direction}", dates[day], dates[-1], target,
                             magnitude=delta, description=f"Permanent x{factor:.2f} on prod {target}"))  # fmt: skip

    # 2) growth-rate change for the whole estate
    day = int(rng.integers(int(0.4 * n_days), int(0.7 * n_days)))
    g2 = rng.choice([-1, 1]) * rng.uniform(0.01, 0.02)
    months_after = np.clip((np.arange(n_days) - day) / 30.44, 0, None)
    cost *= (1 + g2) ** months_after
    events.append(_event("legitimate_change", "growth_rate_change", dates[day], dates[-1], "ALL",
                         description=f"Monthly growth changes by {g2:+.1%}"))  # fmt: skip

    # 3) weekend behaviour change: non-prod weekend shutdown automation is switched off
    day = int(rng.integers(int(0.35 * n_days), int(0.75 * n_days)))
    weekend = np.asarray(dates.dayofweek) >= 5
    rows = np.flatnonzero(np.isin(svc, ["Amazon EC2", "Amazon RDS"]) & (env != "prod"))
    mask = weekend & (np.arange(n_days) >= day)
    cost[np.ix_(rows, np.flatnonzero(mask))] *= 2.4  # ~0.35 -> ~0.85 of weekday level
    events.append(_event("legitimate_change", "weekend_behaviour_change", dates[day], dates[-1], "Amazon EC2",
                         description="Non-prod EC2/RDS no longer shut down at weekends"))  # fmt: skip

    # 4) migration: half of Engineering EC2 decommissioned, cost moves to EKS
    day = int(rng.integers(int(0.5 * n_days), int(0.8 * n_days)))
    ec2 = np.flatnonzero(
        (svc == "Amazon EC2") & (resources["department"].to_numpy() == "Engineering")
    )
    moved = rng.choice(ec2, size=max(1, len(ec2) // 2), replace=False)
    moved_cost = cost[moved, day:].sum(axis=0)
    cost[moved, day:] = 0.0
    eks = np.flatnonzero(svc == "Amazon EKS")
    if len(eks):
        cost[eks, day:] += 0.75 * moved_cost / len(eks)  # containers are denser: 25% cheaper
    events.append(_event("legitimate_change", "migration", dates[day], dates[-1], "Amazon EC2",
                         description="Half of Engineering EC2 migrated to EKS (-25% cost)"))  # fmt: skip
    events.append(_event("legitimate_change", "migration", dates[day], dates[-1], "Amazon EKS",
                         description="Receives migrated Engineering workloads"))  # fmt: skip
    return events


def new_service_launch_day(n_days: int, rng: np.random.Generator) -> int:
    return int(rng.integers(int(0.45 * n_days), int(0.6 * n_days)))


# --------------------------------------------------------------------------- D: typed anomalies
ANOMALY_TYPES = ("point_spike", "sustained", "accidental_provisioning", "drop")


def inject_typed_anomalies(cost: np.ndarray, resources: pd.DataFrame, dates: pd.DatetimeIndex,
                           rng: np.random.Generator, n_per_type: int = 4) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """Returns (events, extra_rows). extra_rows are billing rows for unregistered resources
    (accidental provisioning) as dicts: resource_id, service_name, day_idx, cost."""
    n_days = len(dates)
    events, extra_rows, used = [], [], []
    svc = resources["service_name"].to_numpy()

    def free_day(min_gap=12):
        for _ in range(200):
            d = int(rng.integers(75, n_days - 25))
            if all(abs(d - u) >= min_gap for u in used):
                used.append(d)
                return d
        return None  # window too short to place another anomaly with the required spacing

    for etype in ANOMALY_TYPES:
        for _ in range(n_per_type):
            day = free_day()
            if day is None:
                continue
            if etype == "accidental_provisioning":
                service = str(rng.choice(["Amazon EC2", "Amazon RDS"]))
                duration = int(rng.integers(3, 11))
                daily = float(np.exp(rng.uniform(np.log(80), np.log(500))))
                rid = f"unregistered-{rng.integers(0, 16**8):08x}"
                for d in range(day, day + duration):
                    extra_rows.append(
                        {"resource_id": rid, "service_name": service, "day_idx": d, "cost": daily}
                    )
                events.append(_event("spending_anomaly", etype, dates[day], dates[day + duration - 1], service,
                                     rid, "Unallocated", daily, "Untagged resource provisioned by mistake"))  # fmt: skip
                continue
            service = str(
                rng.choice(
                    ["Amazon EC2", "Amazon RDS", "AWS Lambda", "Amazon S3", "Amazon CloudWatch"]
                )
            )
            cands = np.flatnonzero((svc == service) & (cost[:, day] > 0) & (cost[:, day - 45] > 0))
            if len(cands) == 0:
                continue
            if etype == "drop":  # outage / accidental deletion of a significant resource
                ridx = int(cands[np.argmax(cost[cands, day - 7 : day].mean(axis=1))])
                duration = int(rng.integers(2, 8))
                before = cost[ridx, day : day + duration].copy()
                cost[ridx, day : day + duration] *= rng.uniform(0.0, 0.2)
                magnitude = -float((before - cost[ridx, day : day + duration]).mean())
                desc = "Resource stopped/deleted unexpectedly (spend drop)"
            else:
                ridx = int(rng.choice(cands))
                if etype == "point_spike":
                    duration, daily = 1, float(np.exp(rng.uniform(np.log(40), np.log(450))))
                    desc = "One-day spend spike"
                else:
                    duration, daily = (
                        int(rng.integers(7, 22)),
                        float(np.exp(rng.uniform(np.log(30), np.log(200)))),
                    )
                    desc = "Sustained abnormal spend (e.g. forgotten workload)"
                cost[ridx, day : day + duration] += daily
                magnitude = daily
            r = resources.iloc[ridx]
            events.append(_event("spending_anomaly", etype, dates[day], dates[day + duration - 1], service,
                                 r.resource_id, r.department, magnitude, desc))  # fmt: skip
    return events, extra_rows


def legitimate_level_shift(cost: np.ndarray, resources: pd.DataFrame, dates: pd.DatetimeIndex,
                           rng: np.random.Generator) -> dict:  # fmt: skip
    n_days = len(dates)
    day = int(rng.integers(int(0.4 * n_days), int(0.8 * n_days)))
    rows = np.flatnonzero(
        (resources["service_name"].to_numpy() == "Amazon RDS")
        & (resources["environment"].to_numpy() == "prod")
    )
    factor = rng.uniform(1.3, 1.5)
    delta = cost[rows, day - 7 : day].sum(axis=0).mean() * (factor - 1)
    cost[rows, day:] *= factor
    return _event("legitimate_change", "level_shift_increase", dates[day], dates[-1], "Amazon RDS",
                  magnitude=delta, description=f"New product launch: prod RDS x{factor:.2f}")  # fmt: skip


def data_quality_events(
    billing: pd.DataFrame, dates: pd.DatetimeIndex, rng: np.random.Generator
) -> tuple[pd.DataFrame, list[dict]]:
    """Missing records (1-2 days of one service never arrive), duplicate ingestion (one day
    exported twice) and late-arriving records (x_IngestionDate lagged 5-15 days)."""
    events = []
    day_str = billing["ChargePeriodStart"].str.slice(0, 10)
    n_days = len(dates)
    # missing records
    for _ in range(2):
        d = int(rng.integers(75, n_days - 10))
        length = int(rng.integers(1, 3))
        service = str(rng.choice(["Amazon EC2", "Amazon RDS", "Amazon S3"]))
        days = [dates[d + i].date().isoformat() for i in range(length)]
        mask = day_str.isin(days) & (billing["ServiceName"] == service)
        billing = billing[~mask]
        day_str = day_str[~mask]
        events.append(_event("data_quality", "missing_records", days[0], days[-1], service,
                             description=f"{int(mask.sum())} billing rows never delivered"))  # fmt: skip
    # duplicate ingestion of a full day
    d = dates[int(rng.integers(75, n_days - 10))].date().isoformat()
    dup = billing[day_str == d]
    billing = pd.concat([billing, dup], ignore_index=True)
    events.append(_event("data_quality", "duplicate_ingestion", d, d, "ALL",
                         description=f"Export for {d} ingested twice ({len(dup)} rows)"))  # fmt: skip
    # late-arriving records
    late = rng.random(len(billing)) < 0.02
    lag = np.where(late, rng.integers(5, 16, len(billing)), 1)
    charge = pd.to_datetime(billing["ChargePeriodStart"].str.slice(0, 10))
    billing = billing.assign(
        x_IngestionDate=(charge + pd.to_timedelta(lag, unit="D"))
        .dt.strftime("%Y-%m-%dT00:00:00Z")
        .to_numpy()
    )
    events.append(_event("data_quality", "late_arriving_records", dates[0], dates[-1], "ALL",
                         description=f"{int(late.sum())} rows arrive 5-15 days late (x_IngestionDate)"))  # fmt: skip
    return billing, events


def monthly_credits(billing_template: dict, dates: pd.DatetimeIndex, usage: pd.DataFrame,
                    rng: np.random.Generator) -> tuple[list[dict], list[dict]]:  # fmt: skip
    """A legitimate monthly credit (e.g. promotional / support credit) on the 3rd of each month:
    -2..-4% of the previous month's EC2 usage. Returned as raw billing rows + events."""
    rows, events = [], []
    ec2 = usage[usage["ServiceName"] == "Amazon EC2"]
    monthly = ec2.groupby(ec2["ChargePeriodStart"].str.slice(0, 7))["BilledCost"].sum()
    for month_start in pd.date_range(dates[0], dates[-1], freq="MS")[1:]:
        prev = (month_start - pd.Timedelta(days=1)).strftime("%Y-%m")
        day = month_start + pd.Timedelta(days=2)
        if prev not in monthly.index or day > dates[-1]:
            continue
        amount = -round(float(monthly[prev] * rng.uniform(0.02, 0.04)), 2)
        row = dict(billing_template)
        row.update({
            "BillingPeriodStart": month_start.strftime("%Y-%m-%dT00:00:00Z"),
            "BillingPeriodEnd": (month_start + pd.offsets.MonthBegin(1)).strftime("%Y-%m-%dT00:00:00Z"),
            "ChargePeriodStart": day.strftime("%Y-%m-%dT00:00:00Z"),
            "ChargePeriodEnd": (day + pd.Timedelta(days=1)).strftime("%Y-%m-%dT00:00:00Z"),
            "ChargeCategory": "Credit", "ChargeDescription": "Promotional credit", "ServiceName": "Amazon EC2",
            "ServiceCategory": "Compute", "BilledCost": amount, "EffectiveCost": amount, "ContractedCost": amount,
            "ListCost": 0.0,
        })  # fmt: skip
        rows.append(row)
        events.append(_event("legitimate_change", "credit", day, day, "Amazon EC2", magnitude=amount,
                             description="Monthly provider credit (ChargeCategory=Credit)"))  # fmt: skip
    return rows, events
