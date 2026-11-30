"""Reproducible synthetic cloud billing generator (FOCUS-aligned column names).

The FOCUS sample data published by the FinOps Foundation is excellent for schema
realism but only covers a short time window, which is not enough to learn weekly,
monthly and yearly patterns. This module generates 24 months of daily, resource-level
billing that follows the FOCUS column naming, with:

* per-resource growth trends,
* weekday effects (non-prod workloads switched off at weekends),
* month-end batch spikes (Data Science, Finance) and a Black Friday campaign (Marketing),
* infrastructure changes (an EKS platform launch and an EC2 rightsizing initiative),
* injected, *labelled* spending anomalies (used only to evaluate the detector), and
* realistic data quality issues (duplicates, missing regions, inconsistent currency codes)
  that the Silver layer has to clean up.

Everything is driven by a single seed so results are reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ccip import config

DEPARTMENTS = ("Engineering", "Data Science", "Marketing", "Finance", "Operations")
DEPARTMENT_WEIGHTS = (0.40, 0.25, 0.15, 0.08, 0.12)
# Budget headroom over the planned (expected) spend of each department.
BUDGET_HEADROOM = {
    "Engineering": 1.08,
    "Data Science": 1.02,  # deliberately tight -> budget warnings
    "Marketing": 1.12,
    "Finance": 1.15,
    "Operations": 1.10,
}
ENVIRONMENTS = ("prod", "staging", "dev")
ENVIRONMENT_WEIGHTS = (0.55, 0.20, 0.25)
REGIONS = {
    "eu-central-1": "Europe (Frankfurt)",
    "eu-west-1": "Europe (Ireland)",
    "us-east-1": "US East (N. Virginia)",
}
REGION_WEIGHTS = (0.60, 0.25, 0.15)


@dataclass(frozen=True)
class ServiceSpec:
    name: str
    category: str
    resource_type: str
    id_prefix: str
    unit: str
    unit_price: float
    n_resources: int
    base_cost_range: tuple[float, float]  # EUR/day per resource
    weekend_nonprod: float  # multiplier for non-prod resources on weekends
    weekend_prod: float
    noise: float


SERVICES = (
    ServiceSpec(
        "Amazon EC2",
        "Compute",
        "Virtual Machine",
        "i-",
        "Hours",
        0.096,
        38,
        (8, 40),
        0.35,
        0.97,
        0.05,
    ),
    ServiceSpec(
        "Amazon RDS",
        "Databases",
        "Database Instance",
        "db-",
        "Hours",
        0.21,
        10,
        (15, 45),
        0.40,
        1.00,
        0.04,
    ),
    ServiceSpec(
        "Amazon S3", "Storage", "Bucket", "s3-", "GB-Month", 0.0008, 20, (2, 10), 1.00, 1.00, 0.02
    ),
    ServiceSpec(
        "AWS Lambda",
        "Compute",
        "Function",
        "fn-",
        "Requests",
        0.0000004,
        16,
        (1, 8),
        0.60,
        0.80,
        0.10,
    ),
    ServiceSpec(
        "Amazon EKS",
        "Compute",
        "Kubernetes Cluster",
        "eks-",
        "Hours",
        0.10,
        3,
        (45, 80),
        0.50,
        1.00,
        0.04,
    ),
    ServiceSpec(
        "Amazon CloudWatch",
        "Management and Governance",
        "Log Group",
        "cw-",
        "GB",
        0.57,
        8,
        (2, 7),
        0.70,
        1.00,
        0.06,
    ),
)

ANOMALY_TEMPLATES = (
    ("Amazon EC2", "Forgotten GPU instance left running after an experiment"),
    ("Amazon EC2", "Autoscaling group misconfiguration scaled out to max capacity"),
    ("AWS Lambda", "Retry storm: function invoked recursively after a deployment"),
    ("AWS Lambda", "Unbounded event source mapping after queue backlog"),
    ("Amazon RDS", "Accidental Multi-AZ upgrade on a non-prod database"),
    ("Amazon S3", "Large cross-region replication job / egress burst"),
    ("Amazon CloudWatch", "Debug-level logging enabled in production"),
    ("Amazon EKS", "Runaway node pool after a failed cluster autoscaler rollout"),
)

EKS_LAUNCH = pd.Timestamp("2025-06-02")
EC2_RIGHTSIZING = pd.Timestamp("2025-09-15")


@dataclass
class SyntheticDataset:
    billing: pd.DataFrame
    resources: pd.DataFrame
    budgets: pd.DataFrame
    anomaly_labels: pd.DataFrame

    def write_csv(self, out_dir: Path) -> dict[str, Path]:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "billing": out_dir / config.RAW_BILLING,
            "resources": out_dir / config.RAW_RESOURCES,
            "budgets": out_dir / config.RAW_BUDGETS,
            "anomaly_labels": out_dir / config.RAW_ANOMALY_LABELS,
        }
        self.billing.to_csv(paths["billing"], index=False)
        self.resources.to_csv(paths["resources"], index=False)
        self.budgets.to_csv(paths["budgets"], index=False)
        self.anomaly_labels.to_csv(paths["anomaly_labels"], index=False)
        return paths


def _make_resources(
    rng: np.random.Generator, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DataFrame:
    rows = []
    span_days = (end - start).days
    for spec in SERVICES:
        for i in range(spec.n_resources):
            env = rng.choice(ENVIRONMENTS, p=ENVIRONMENT_WEIGHTS)
            dept = rng.choice(DEPARTMENTS, p=DEPARTMENT_WEIGHTS)
            if spec.name == "Amazon EKS":
                env, created = ("prod", "prod", "staging")[i], EKS_LAUNCH
                dept = "Engineering"
            else:
                # ~80% exist from the start; the rest are launched during the period (growth)
                if rng.random() < 0.8:
                    created = start - pd.Timedelta(days=int(rng.integers(30, 900)))
                else:
                    created = start + pd.Timedelta(days=int(rng.integers(30, span_days - 60)))
            decommissioned = pd.NaT
            if env != "prod" and created < start and rng.random() < 0.12:
                decommissioned = start + pd.Timedelta(days=int(rng.integers(120, span_days - 30)))
            base = rng.uniform(*spec.base_cost_range)
            if env == "dev":
                base *= 0.6
            rid = f"{spec.id_prefix}{rng.integers(0, 16**10):010x}"
            rows.append(
                {
                    "resource_id": rid,
                    "resource_name": f"{dept.lower().replace(' ', '-')}-{env}-{spec.id_prefix.rstrip('-')}-{i:02d}",
                    "service_name": spec.name,
                    "resource_type": spec.resource_type,
                    "department": dept,
                    "environment": env,
                    "cost_center": f"CC-{DEPARTMENTS.index(dept) + 1:02d}00",
                    "region_id": rng.choice(list(REGIONS), p=REGION_WEIGHTS),
                    "created_date": created.normalize(),
                    "decommissioned_date": decommissioned,
                    "sim_base_cost": base,
                    "sim_growth": float(np.clip(rng.normal(0.016, 0.01), -0.01, 0.045)),
                }
            )
    return pd.DataFrame(rows)


def _expected_cost_matrix(
    resources: pd.DataFrame, dates: pd.DatetimeIndex, start: pd.Timestamp
) -> np.ndarray:
    """Noise-free expected daily cost, shape (n_resources, n_days)."""
    specs = {s.name: s for s in SERVICES}
    n_res, n_days = len(resources), len(dates)
    months_elapsed = np.asarray((dates - start).days, dtype=float) / 30.44
    weekend = np.asarray(dates.dayofweek) >= 5
    days_in_month = np.asarray(dates.days_in_month)
    day = np.asarray(dates.day)
    month_end = day > days_in_month - 3
    december = np.asarray(dates.month) == 12
    black_friday_week = (np.asarray(dates.month) == 11) & (day >= 24)

    m = np.zeros((n_res, n_days))
    for idx, r in enumerate(resources.itertuples(index=False)):
        spec = specs[r.service_name]
        prod = r.environment == "prod"
        cost = r.sim_base_cost * (1 + r.sim_growth) ** months_elapsed
        weekend_factor = spec.weekend_prod if prod else spec.weekend_nonprod
        cost = cost * np.where(weekend, weekend_factor, 1.0)
        if r.department == "Data Science":
            cost = cost * np.where(month_end, 1.30, 1.0)
        elif r.department == "Finance":
            cost = cost * np.where(month_end, 1.20, 1.0)
        if r.department == "Marketing" and prod:
            cost = cost * np.where(black_friday_week, 1.45, 1.0)
        if not prod:
            cost = cost * np.where(december, 0.85, 1.0)
        if r.service_name == "Amazon EC2" and r.department == "Engineering":
            cost = cost * np.where(np.asarray(dates >= EC2_RIGHTSIZING), 0.82, 1.0)
        if r.service_name == "Amazon S3":
            cost = cost * (1 + 0.004 * months_elapsed)  # storage accumulates
        alive = np.asarray(dates >= r.created_date)
        if pd.notna(r.decommissioned_date):
            alive &= np.asarray(dates < r.decommissioned_date)
        m[idx] = cost * alive
    return m


def _make_budgets(
    resources: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp, rng: np.random.Generator
) -> pd.DataFrame:
    """Annual plan per department, spread flat across months (as finance teams typically do)."""
    plan_end = (end + pd.DateOffset(months=4)).to_period("M").to_timestamp(how="end").normalize()
    dates = pd.date_range(start, plan_end, freq="D")
    expected = _expected_cost_matrix(resources, dates, start)
    daily = (
        pd.DataFrame(expected.T, index=dates, columns=resources["department"])
        .T.groupby(level=0)
        .sum()
        .T
    )
    monthly = daily.resample("MS").sum()
    rows = []
    for dept in DEPARTMENTS:
        for year, grp in monthly[dept].groupby(monthly.index.year):
            # plan = average expected month of the year (so growth causes late-year pressure)
            plan = grp.mean() * BUDGET_HEADROOM[dept]
            for month in grp.index:
                rows.append(
                    {
                        "department": dept,
                        "month": month.date().isoformat(),
                        "allocated_budget": round(float(plan) / 50) * 50,
                        "currency": "EUR",
                        "fiscal_year": int(year),
                    }
                )
    return pd.DataFrame(rows)


def _inject_anomalies(
    cost: np.ndarray,
    resources: pd.DataFrame,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    n: int,
) -> pd.DataFrame:
    labels = []
    used_days: set[int] = set()
    templates = list(ANOMALY_TEMPLATES)
    attempts = 0
    while len(labels) < n and attempts < 500:
        attempts += 1
        service, description = templates[len(labels) % len(templates)]
        candidates = np.flatnonzero(resources["service_name"].to_numpy() == service)
        day = int(rng.integers(60, len(dates) - 3))
        if any(abs(day - d) < 10 for d in used_days):
            continue
        # only established resources (running for >= 45 days) get labelled anomalies
        alive = candidates[(cost[candidates, day] > 0) & (cost[candidates, day - 45] > 0)]
        if len(alive) == 0:
            continue
        ridx = int(rng.choice(alive))
        duration = int(rng.integers(1, 4))
        # log-uniform size: a mix of obvious and subtle anomalies (EUR/day on top of normal spend)
        extra = float(np.exp(rng.uniform(np.log(40), np.log(450))))
        cost[ridx, day : day + duration] += extra
        used_days.add(day)
        r = resources.iloc[ridx]
        labels.append(
            {
                "anomaly_id": f"A{len(labels) + 1:02d}",
                "start_date": dates[day].date().isoformat(),
                "end_date": dates[day + duration - 1].date().isoformat(),
                "resource_id": r.resource_id,
                "service_name": service,
                "department": r.department,
                "environment": r.environment,
                "extra_cost_per_day": round(extra, 2),
                "description": description,
            }
        )
    return pd.DataFrame(labels).sort_values("start_date").reset_index(drop=True)


def generate(
    start: str = "2024-12-01",
    end: str = "2026-11-30",
    seed: int = config.SETTINGS.random_seed,
    n_anomalies: int = 14,
    dq_issues: bool = True,
) -> SyntheticDataset:
    """Generate the full synthetic dataset (billing, resources, budgets, anomaly labels)."""
    rng = np.random.default_rng(seed)
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    dates = pd.date_range(start_ts, end_ts, freq="D")
    resources = _make_resources(rng, start_ts, end_ts)

    expected = _expected_cost_matrix(resources, dates, start_ts)
    noise_sd = np.array(
        [
            {s.name: s.noise for s in SERVICES}[svc] * (1.6 if env == "dev" else 1.0)
            for svc, env in zip(resources["service_name"], resources["environment"], strict=True)
        ]
    )[:, None]
    cost = expected * rng.lognormal(mean=-0.5 * noise_sd**2, sigma=noise_sd, size=expected.shape)
    labels = _inject_anomalies(cost, resources, dates, rng, n_anomalies)
    budgets = _make_budgets(resources, start_ts, end_ts, rng)

    # ---- long billing table (only days where the resource existed) ----
    res_idx, day_idx = np.nonzero(cost > 0)
    specs = {s.name: s for s in SERVICES}
    r = resources.iloc[res_idx].reset_index(drop=True)
    charge_start = dates[day_idx]
    billed = np.round(cost[res_idx, day_idx], 4)
    unit_price = r["service_name"].map(lambda s: specs[s].unit_price).to_numpy()
    billing = pd.DataFrame(
        {
            "BillingAccountId": "123456789012",
            "SubAccountId": r["cost_center"].to_numpy(),
            "ProviderName": "AWS (synthetic)",
            "BillingPeriodStart": charge_start.to_period("M").to_timestamp().strftime("%Y-%m-%d"),
            "ChargePeriodStart": charge_start.strftime("%Y-%m-%d"),
            "ChargePeriodEnd": (charge_start + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
            "ChargeCategory": "Usage",
            "ServiceCategory": r["service_name"].map(lambda s: specs[s].category).to_numpy(),
            "ServiceName": r["service_name"].to_numpy(),
            "RegionId": r["region_id"].to_numpy(),
            "RegionName": r["region_id"].map(REGIONS).to_numpy(),
            "ResourceId": r["resource_id"].to_numpy(),
            "ResourceName": r["resource_name"].to_numpy(),
            "ResourceType": r["resource_type"].to_numpy(),
            "ConsumedQuantity": np.round(billed / unit_price, 3),
            "ConsumedUnit": r["service_name"].map(lambda s: specs[s].unit).to_numpy(),
            "ListUnitPrice": unit_price,
            "BilledCost": billed,
            "EffectiveCost": billed,
            "BillingCurrency": "EUR",
        }
    )

    if dq_issues:
        n = len(billing)
        dup = billing.sample(frac=0.004, random_state=seed)
        billing.loc[rng.choice(n, size=int(n * 0.003), replace=False), "RegionName"] = None
        billing.loc[rng.choice(n, size=int(n * 0.003), replace=False), "RegionId"] = None
        billing.loc[rng.choice(n, size=int(n * 0.01), replace=False), "BillingCurrency"] = "eur"
        billing = pd.concat([billing, dup], ignore_index=True)
        billing = billing.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    resources_out = resources.drop(columns=["sim_base_cost", "sim_growth"]).copy()
    for col in ("created_date", "decommissioned_date"):
        resources_out[col] = pd.to_datetime(resources_out[col]).dt.strftime("%Y-%m-%d")
    return SyntheticDataset(
        billing=billing, resources=resources_out, budgets=budgets, anomaly_labels=labels
    )
