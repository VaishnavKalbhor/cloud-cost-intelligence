"""Reproducible synthetic cloud billing generator (FOCUS 1.0-style columns, partial compatibility).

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

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from ccip import config
from ccip.data import scenarios as sc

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

NEW_SERVICE = ServiceSpec(
    "Amazon SageMaker",
    "AI and Machine Learning",
    "Notebook / Training Job",
    "ml-",
    "Hours",
    0.25,
    4,
    (20, 60),
    0.5,
    0.9,
    0.08,
)  # only introduced in scenario C
ALL_SPECS = {s.name: s for s in (*SERVICES, NEW_SERVICE)}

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
    events: pd.DataFrame  # ground truth: spending_anomaly | legitimate_change | data_quality
    scenario: str = "reference"
    seed: int = 0

    @property
    def anomaly_labels(self) -> pd.DataFrame:
        return self.events[self.events["category"] == "spending_anomaly"].reset_index(drop=True)

    def write_csv(self, out_dir: Path, labels_dir: Path | None = None) -> dict[str, Path]:
        """Model inputs go to `out_dir`; ground truth goes to a *separate* `labels_dir`."""
        out_dir = Path(out_dir)
        labels_dir = Path(labels_dir) if labels_dir else out_dir.parent / "labels"
        out_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)
        paths = {
            "billing": out_dir / config.RAW_BILLING,
            "resources": out_dir / config.RAW_RESOURCES,
            "budgets": out_dir / config.RAW_BUDGETS,
            "events": labels_dir / config.LABELS_EVENTS,
        }
        self.billing.to_csv(paths["billing"], index=False)
        self.resources.to_csv(paths["resources"], index=False)
        self.budgets.to_csv(paths["budgets"], index=False)
        self.events.to_csv(paths["events"], index=False)
        meta = {"source": "synthetic", "scenario": self.scenario, "seed": self.seed,
                "description": f"Synthetic FOCUS-style billing, scenario {self.scenario}, seed {self.seed}"}  # fmt: skip
        (out_dir / config.RAW_METADATA).write_text(json.dumps(meta, indent=2))
        paths["metadata"] = out_dir / config.RAW_METADATA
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
    specs = ALL_SPECS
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


def _make_budgets(resources: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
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
    if not labels:
        return pd.DataFrame(columns=["anomaly_id", "start_date", "end_date", "resource_id", "service_name",
                                     "department", "environment", "extra_cost_per_day", "description"])  # fmt: skip
    return pd.DataFrame(labels).sort_values("start_date").reset_index(drop=True)


def _new_service_resources(rng: np.random.Generator, launch: pd.Timestamp) -> pd.DataFrame:
    rows = []
    for i in range(NEW_SERVICE.n_resources):
        env = ("prod", "prod", "dev", "staging")[i]
        rows.append({
            "resource_id": f"{NEW_SERVICE.id_prefix}{rng.integers(0, 16**10):010x}",
            "resource_name": f"data-science-{env}-ml-{i:02d}",
            "service_name": NEW_SERVICE.name, "resource_type": NEW_SERVICE.resource_type,
            "department": "Data Science", "environment": env, "cost_center": "CC-0200",
            "region_id": "eu-central-1", "created_date": launch + pd.Timedelta(days=7 * i),
            "decommissioned_date": pd.NaT, "sim_base_cost": rng.uniform(*NEW_SERVICE.base_cost_range),
            "sim_growth": float(rng.uniform(0.02, 0.05)),
        })  # fmt: skip
    return pd.DataFrame(rows)


def _iso(ts: pd.DatetimeIndex | pd.Series) -> np.ndarray:
    return np.asarray(pd.DatetimeIndex(ts).strftime("%Y-%m-%dT00:00:00Z"))


def _billing_frame(resource_ids, service_names, resources_lookup: pd.DataFrame, charge_start: pd.DatetimeIndex,
                   billed: np.ndarray) -> pd.DataFrame:  # fmt: skip
    """Build FOCUS-style rows. All 23 FOCUS 1.0 Mandatory columns are present (values are synthetic)."""
    specs = ALL_SPECS
    svc = pd.Series(service_names)
    meta = resources_lookup.reindex(resource_ids)
    unit_price = svc.map(lambda x: specs[x].unit_price).to_numpy()
    qty = np.round(billed / unit_price, 3)
    dept = meta["department"].fillna("Unallocated").to_numpy()
    env = meta["environment"].fillna("unknown").to_numpy()
    region = meta["region_id"].fillna("eu-central-1").to_numpy()
    month = charge_start.to_period("M").to_timestamp()
    tags = [
        json.dumps({"department": d, "environment": e}) if d != "Unallocated" else "{}"
        for d, e in zip(dept, env, strict=True)
    ]
    return pd.DataFrame({
        "BillingAccountId": "123456789012",
        "BillingAccountName": "Synthetic Org",
        "SubAccountId": meta["cost_center"].fillna("CC-0000").to_numpy(),
        "ProviderName": "AWS (synthetic)",
        "PublisherName": "AWS (synthetic)",
        "InvoiceIssuerName": "AWS (synthetic)",
        "BillingPeriodStart": _iso(month),
        "BillingPeriodEnd": _iso(month + pd.offsets.MonthBegin(1)),
        "ChargePeriodStart": _iso(charge_start),
        "ChargePeriodEnd": _iso(charge_start + pd.Timedelta(days=1)),
        "ChargeCategory": "Usage",
        "ChargeClass": None,
        "ChargeDescription": [f"{x} usage" for x in svc],
        "ChargeFrequency": "Usage-Based",
        "ServiceCategory": svc.map(lambda x: specs[x].category).to_numpy(),
        "ServiceName": svc.to_numpy(),
        "RegionId": region,
        "RegionName": pd.Series(region).map(REGIONS).to_numpy(),
        "ResourceId": np.asarray(resource_ids),
        "ResourceName": meta["resource_name"].fillna(pd.Series(resource_ids, index=meta.index)).to_numpy(),
        "ResourceType": svc.map(lambda x: specs[x].resource_type).to_numpy(),
        "ConsumedQuantity": qty,
        "ConsumedUnit": svc.map(lambda x: specs[x].unit).to_numpy(),
        "PricingQuantity": qty,
        "PricingUnit": svc.map(lambda x: specs[x].unit).to_numpy(),
        "ListUnitPrice": unit_price,
        "ListCost": billed,  # no negotiated discount in the synthetic data
        "ContractedCost": billed,
        "BilledCost": billed,
        "EffectiveCost": billed,
        "BillingCurrency": "EUR",
        "Tags": tags,
    })  # fmt: skip


def generate(
    start: str = "2024-12-01",
    end: str = "2026-11-30",
    seed: int = config.SETTINGS.random_seed,
    n_anomalies: int | None = None,
    dq_issues: bool = True,
    scenario: str = "reference",
) -> SyntheticDataset:
    """Generate billing, resources, budgets and ground-truth events for one scenario.

    The `reference` scenario reproduces the original (Phase 1) generator exactly.
    """
    cfg = sc.SCENARIOS[scenario]
    n_anomalies = cfg.n_reference_anomalies if n_anomalies is None else n_anomalies
    rng = np.random.default_rng(seed)
    srng = sc.scenario_rng(seed, scenario)  # scenario-specific draws never touch `rng`
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    dates = pd.date_range(start_ts, end_ts, freq="D")
    base_resources = _make_resources(rng, start_ts, end_ts)
    resources = base_resources
    if cfg.structural_changes:
        launch = dates[sc.new_service_launch_day(len(dates), srng)]
        resources = pd.concat(
            [base_resources, _new_service_resources(srng, launch)], ignore_index=True
        )

    expected = _expected_cost_matrix(resources, dates, start_ts)
    noise_sd = (
        cfg.noise_scale
        * np.array(
            [
                ALL_SPECS[svc].noise * (1.6 if env == "dev" else 1.0)
                for svc, env in zip(
                    resources["service_name"], resources["environment"], strict=True
                )
            ]
        )[:, None]
    )
    if cfg.structural_changes:  # keep the reference noise stream for the original resources
        n0 = len(base_resources)
        noise = rng.lognormal(
            mean=-0.5 * noise_sd[:n0] ** 2, sigma=noise_sd[:n0], size=(n0, len(dates))
        )
        extra = srng.lognormal(
            mean=-0.5 * noise_sd[n0:] ** 2,
            sigma=noise_sd[n0:],
            size=(len(resources) - n0, len(dates)),
        )
        noise = np.vstack([noise, extra])
    else:
        noise = rng.lognormal(mean=-0.5 * noise_sd**2, sigma=noise_sd, size=expected.shape)
    cost = expected * noise

    events: list[dict] = []
    if cfg.service_specific_patterns or cfg.ar1_sigma > 0 or cfg.n_regime_changes_per_service:
        sc.apply_variable_workload(cost, resources, dates, cfg, srng)
    if cfg.structural_changes:
        events += sc.apply_structural_changes(cost, resources, dates, srng)
        events.append(sc._event("legitimate_change", "new_service", launch, dates[-1], NEW_SERVICE.name,
                                department="Data Science", description="New ML platform introduced"))  # fmt: skip
    labels = _inject_anomalies(cost, resources, dates, rng, n_anomalies)
    for r in labels.itertuples():
        events.append(sc._event("spending_anomaly", "spike_1_3d", r.start_date, r.end_date, r.service_name,
                                r.resource_id, r.department, r.extra_cost_per_day, r.description))  # fmt: skip
    extra_rows: list[dict] = []
    if cfg.typed_anomalies:
        typed, extra_rows = sc.inject_typed_anomalies(cost, resources, dates, srng)
        events += typed
        events.append(sc.legitimate_level_shift(cost, resources, dates, srng))
    budgets = _make_budgets(base_resources, start_ts, end_ts)  # plans don't know future changes

    # ---- long billing table (only days where the resource existed) ----
    res_idx, day_idx = np.nonzero(cost > 0)
    lookup = resources.set_index("resource_id")
    billing = _billing_frame(resources["resource_id"].to_numpy()[res_idx], resources["service_name"].to_numpy()[res_idx],
                             lookup, dates[day_idx], np.round(cost[res_idx, day_idx], 4))  # fmt: skip
    if extra_rows:
        x = pd.DataFrame(extra_rows)
        billing = pd.concat([billing, _billing_frame(x["resource_id"].to_numpy(), x["service_name"].to_numpy(), lookup,
                                                     dates[x["day_idx"].to_numpy()], np.round(x["cost"].to_numpy(), 4))],
                            ignore_index=True)  # fmt: skip

    if dq_issues:
        n = len(billing)
        dup = billing.sample(frac=0.004, random_state=seed)
        billing.loc[rng.choice(n, size=int(n * 0.003), replace=False), "RegionName"] = None
        billing.loc[rng.choice(n, size=int(n * 0.003), replace=False), "RegionId"] = None
        billing.loc[rng.choice(n, size=int(n * 0.01), replace=False), "BillingCurrency"] = "eur"
        billing = pd.concat([billing, dup], ignore_index=True)
        billing = billing.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    if cfg.typed_anomalies:  # legitimate credits
        template = billing.iloc[0].to_dict() | {"ResourceId": None, "ResourceName": None, "ResourceType": None,
                                                "RegionId": None, "RegionName": None, "ConsumedQuantity": None,
                                                "PricingQuantity": None, "Tags": "{}", "SubAccountId": "CC-0000",
                                                "BillingCurrency": "EUR", "ChargeClass": None}  # fmt: skip
        credit_rows, credit_events = sc.monthly_credits(template, dates, billing, srng)
        billing = pd.concat([billing, pd.DataFrame(credit_rows)], ignore_index=True)
        events += credit_events
    if cfg.data_quality_events:
        billing, dq_events = sc.data_quality_events(billing, dates, srng)
        events += dq_events
    else:
        charge = pd.to_datetime(billing["ChargePeriodStart"].str.slice(0, 10))
        billing["x_IngestionDate"] = _iso(charge + pd.Timedelta(days=1))

    resources_out = resources.drop(columns=["sim_base_cost", "sim_growth"]).copy()
    for col in ("created_date", "decommissioned_date"):
        resources_out[col] = pd.to_datetime(resources_out[col]).dt.strftime("%Y-%m-%d")
    ev = pd.DataFrame(events, columns=["category", "type", "start_date", "end_date", "service_name", "resource_id",
                                       "department", "magnitude_per_day", "description"])  # fmt: skip
    ev = ev.sort_values(["start_date", "category"]).reset_index(drop=True)
    ev.insert(0, "event_id", [f"E{i + 1:03d}" for i in range(len(ev))])
    return SyntheticDataset(billing=billing.reset_index(drop=True), resources=resources_out, budgets=budgets,
                            events=ev, scenario=scenario, seed=seed)  # fmt: skip
