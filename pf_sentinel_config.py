"""
pf_sentinel_config.py
─────────────────────
Post Fiat Yield Sentinel — Configuration Loader and Validator

Loads a YAML (or JSON) config file, validates every field with human-readable
error messages, and returns a SentinelConfig object ready for use by
pf_sentinel_service.py.

Validation covers:
  1. File existence and parse errors
  2. Missing required top-level and per-pool fields
  3. Unknown protocol types
  4. Invalid data types (wrong type for a field)
  5. Out-of-range numeric values (e.g. fractions outside 0–1)
  6. Logical contradictions (e.g. critical threshold looser than warn)
  7. Malformed date strings (YYYY-MM-DD required for Pendle maturity)
  8. Malformed webhook URLs (must be https://)
  9. Empty pool list after filtering disabled pools

Human-readable error format:
  [CONFIG ERROR] <location>: <what is wrong>. <how to fix it>.

Multiple errors are collected before raising — a single validation pass
reports all problems, not just the first one found.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Optional

# ── YAML support: stdlib fallback to JSON if PyYAML is absent ─────────────────
try:
    import yaml as _yaml_lib
    def _load_file(path: str) -> Any:
        with open(path, encoding="utf-8") as f:
            return _yaml_lib.safe_load(f)
    _YAML_AVAILABLE = True
except ImportError:
    _yaml_lib = None
    def _load_file(path: str) -> Any:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    _YAML_AVAILABLE = False


# ─────────────────────────────────────────────────────────────────────────────
# Validated config dataclasses — returned by load_and_validate()
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SentinelSettings:
    schedule_interval_hours: float
    log_dir: str
    run_log_filename: str
    alerts_log_filename: str
    webhook_url: Optional[str]


@dataclass
class PendlePoolCfg:
    name: str
    pool_id: str
    chain_id: int
    protocol_name: str
    maturity: datetime
    position_usd: float
    # baselines
    apy_baseline: float
    tvl_baseline: float
    underlying_baseline: float
    pendle_emission_baseline: float
    # options
    pendle_trailing_est: float
    # thresholds
    pendle_drift_warn_pct: float
    pendle_drift_critical_pct: float
    maturity_warn_days: float
    maturity_critical_days: float
    liquidity_warn_usd: float
    liquidity_critical_usd: float
    tvl_conservative_factor: float


@dataclass
class MorphoVaultCfg:
    name: str
    vault_address: str
    chain_id: int
    protocol_name: str
    asset_decimals: int
    position_usd: float
    # baselines
    net_apy_baseline: float
    base_apy_baseline: float
    tvl_baseline: float
    # thresholds
    apy_warn_pct: float
    apy_crit_pct: float
    base_apy_warn_pct: float
    base_apy_crit_pct: float
    tvl_warn_frac: float
    tvl_crit_frac: float


@dataclass
class HLPVaultCfg:
    name: str
    vault_address: str
    protocol_name: str
    position_usd: float
    # baselines
    apr_baseline: float
    tvl_baseline: float
    # thresholds
    apr_warn_pct: float
    apr_crit_pct: float
    tvl_warn_frac: float
    tvl_crit_frac: float
    pnl_24h_warn: float
    pnl_24h_crit: float


@dataclass
class SentinelConfig:
    settings: SentinelSettings
    pendle_pools: list[PendlePoolCfg] = field(default_factory=list)
    morpho_vaults: list[MorphoVaultCfg] = field(default_factory=list)
    hlp_vaults: list[HLPVaultCfg] = field(default_factory=list)
    source_path: str = ""

    @property
    def total_pools(self) -> int:
        return len(self.pendle_pools) + len(self.morpho_vaults) + len(self.hlp_vaults)


# ─────────────────────────────────────────────────────────────────────────────
# Validation error collection
# ─────────────────────────────────────────────────────────────────────────────

class ConfigValidationError(Exception):
    """Raised when one or more config validation rules fail."""
    def __init__(self, errors: list[str]):
        self.errors = errors
        bullet_list = "\n".join(f"  • {e}" for e in errors)
        super().__init__(
            f"\n[CONFIG VALIDATION FAILED] {len(errors)} error(s) found:\n{bullet_list}\n"
        )


class _Validator:
    """Collects validation errors across the full config before raising."""

    def __init__(self, source_path: str):
        self.errors: list[str] = []
        self.source = os.path.basename(source_path)

    def err(self, location: str, problem: str, fix: str) -> None:
        self.errors.append(f"[{self.source}] {location}: {problem}. {fix}")

    def require(self, d: dict, key: str, loc: str, type_: type, positive: bool = False) -> Any:
        """Check key exists, has the right type, and optionally is > 0."""
        if key not in d or d[key] is None:
            self.err(loc, f"Required field '{key}' is missing or null",
                     f"Add '{key}: <value>' under '{loc}'")
            return None
        val = d[key]
        if not isinstance(val, (type_, int, float) if type_ is float else type_):
            # Allow int where float is expected
            if type_ is float and isinstance(val, int):
                return float(val)
            self.err(loc, f"Field '{key}' must be {type_.__name__}, got {type(val).__name__} ({val!r})",
                     f"Change '{key}' to a valid {type_.__name__} value")
            return None
        if positive and isinstance(val, (int, float)) and val <= 0:
            self.err(loc, f"Field '{key}' must be > 0, got {val}",
                     f"Set '{key}' to a positive number")
            return None
        return float(val) if type_ is float else val

    def require_frac(self, d: dict, key: str, loc: str,
                     low: float = 0.0, high: float = 1.0) -> Optional[float]:
        """Check key is a float in (low, high]."""
        val = self.require(d, key, loc, float)
        if val is None:
            return None
        if not (low < val <= high):
            self.err(loc, f"Field '{key}' must be in ({low}, {high}], got {val}",
                     f"Set '{key}' to a decimal fraction, e.g. 0.50 for 50%")
            return None
        return val

    def check_logical_pair(self, d: dict, warn_key: str, crit_key: str,
                            loc: str, direction: str = "lt") -> None:
        """Ensure critical threshold is stricter than warn threshold."""
        w = d.get(warn_key)
        c = d.get(crit_key)
        if w is None or c is None:
            return  # already flagged as missing
        w, c = float(w), float(c)
        if direction == "lt" and not (c < w):
            self.err(loc,
                     f"'{crit_key}' ({c}) must be strictly less than '{warn_key}' ({w})",
                     f"Set '{crit_key}' to a value lower than '{warn_key}'")
        elif direction == "gt" and not (c > w):
            self.err(loc,
                     f"'{crit_key}' ({c}) must be strictly greater than '{warn_key}' ({w})",
                     f"Set '{crit_key}' to a value higher than '{warn_key}'")

    def raise_if_errors(self) -> None:
        if self.errors:
            raise ConfigValidationError(self.errors)


# ─────────────────────────────────────────────────────────────────────────────
# Protocol-specific validators
# ─────────────────────────────────────────────────────────────────────────────

_KNOWN_PROTOCOLS = {"pendle", "morpho", "hlp"}
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_HTTPS_RE = re.compile(r"^https://")


def _validate_pendle(pool: dict, idx: int, v: _Validator) -> Optional[PendlePoolCfg]:
    loc = f"pools[{idx}] '{pool.get('name', '?')}'"

    pool_id   = v.require(pool, "pool_id",       loc, str)
    chain_id  = v.require(pool, "chain_id",       loc, int)
    proto_n   = v.require(pool, "protocol_name",  loc, str)
    mat_str   = v.require(pool, "maturity",       loc, str)
    pos_usd   = v.require(pool, "position_usd",   loc, float, positive=True)

    # Maturity date format
    maturity_dt = None
    if mat_str is not None:
        if not _DATE_RE.match(str(mat_str)):
            v.err(loc, f"'maturity' must be in YYYY-MM-DD format, got {mat_str!r}",
                  "Use ISO date format, e.g. '2026-10-15'")
        else:
            try:
                maturity_dt = datetime.strptime(str(mat_str), "%Y-%m-%d").replace(tzinfo=timezone.utc)
            except ValueError:
                v.err(loc, f"'maturity' value {mat_str!r} is not a valid calendar date",
                      "Check that month and day values are in valid ranges")

    # Baselines
    bl = pool.get("baselines") or {}
    if not isinstance(bl, dict):
        v.err(loc, "'baselines' must be a mapping", "Add a 'baselines:' block with apy, tvl, underlying_apy, pendle_emission_apy")
        bl = {}
    apy_bl  = v.require(bl, "apy",                  f"{loc}.baselines", float, positive=True)
    tvl_bl  = v.require(bl, "tvl",                  f"{loc}.baselines", float, positive=True)
    und_bl  = v.require(bl, "underlying_apy",        f"{loc}.baselines", float, positive=True)
    pem_bl  = v.require(bl, "pendle_emission_apy",   f"{loc}.baselines", float, positive=True)

    # Options (all optional with defaults)
    opts = pool.get("options") or {}
    trailing_est = float(opts.get("pendle_trailing_est", 0.0))

    # Thresholds (all optional with defaults)
    th = pool.get("thresholds") or {}
    pdw  = float(th.get("pendle_drift_warn_pct",     -40.0))
    pdc  = float(th.get("pendle_drift_critical_pct", -70.0))
    mw   = float(th.get("maturity_warn_days",         30.0))
    mc   = float(th.get("maturity_critical_days",     14.0))
    lw   = float(th.get("liquidity_warn_usd",     500_000.0))
    lc   = float(th.get("liquidity_critical_usd", 100_000.0))
    tcf  = float(th.get("tvl_conservative_factor",    0.92))

    # Validate threshold logic
    if pdw >= 0:
        v.err(f"{loc}.thresholds",
              f"'pendle_drift_warn_pct' must be negative (got {pdw})",
              "Set to a negative percentage, e.g. -40.0")
    if pdc >= pdw:
        v.err(f"{loc}.thresholds",
              f"'pendle_drift_critical_pct' ({pdc}) must be less than 'pendle_drift_warn_pct' ({pdw})",
              "Critical threshold must be more negative than warn, e.g. -70.0 < -40.0")
    if mc >= mw:
        v.err(f"{loc}.thresholds",
              f"'maturity_critical_days' ({mc}) must be less than 'maturity_warn_days' ({mw})",
              "Critical window must be shorter than warn window")
    if lc >= lw:
        v.err(f"{loc}.thresholds",
              f"'liquidity_critical_usd' ({lc}) must be less than 'liquidity_warn_usd' ({lw})",
              "Critical liquidity floor must be lower than warn floor")
    if not (0 < tcf <= 1.0):
        v.err(f"{loc}.thresholds",
              f"'tvl_conservative_factor' must be in (0, 1], got {tcf}",
              "Typical value is 0.92 (8% overcount discount)")

    if v.errors:
        return None  # don't construct partial object

    return PendlePoolCfg(
        name=pool.get("name", ""),
        pool_id=pool_id,
        chain_id=int(chain_id),
        protocol_name=proto_n,
        maturity=maturity_dt,
        position_usd=pos_usd,
        apy_baseline=apy_bl,
        tvl_baseline=tvl_bl,
        underlying_baseline=und_bl,
        pendle_emission_baseline=pem_bl,
        pendle_trailing_est=trailing_est,
        pendle_drift_warn_pct=pdw,
        pendle_drift_critical_pct=pdc,
        maturity_warn_days=mw,
        maturity_critical_days=mc,
        liquidity_warn_usd=lw,
        liquidity_critical_usd=lc,
        tvl_conservative_factor=tcf,
    )


def _validate_morpho(pool: dict, idx: int, v: _Validator) -> Optional[MorphoVaultCfg]:
    loc = f"pools[{idx}] '{pool.get('name', '?')}'"

    vault_addr = v.require(pool, "vault_address",   loc, str)
    chain_id   = v.require(pool, "chain_id",         loc, int)
    proto_n    = v.require(pool, "protocol_name",    loc, str)
    decimals   = v.require(pool, "asset_decimals",   loc, int)
    pos_usd    = v.require(pool, "position_usd",     loc, float, positive=True)

    bl = pool.get("baselines") or {}
    if not isinstance(bl, dict):
        v.err(loc, "'baselines' must be a mapping", "Add net_apy, base_apy, tvl under 'baselines:'")
        bl = {}
    net_bl  = v.require(bl, "net_apy",  f"{loc}.baselines", float, positive=True)
    base_bl = v.require(bl, "base_apy", f"{loc}.baselines", float, positive=True)
    tvl_bl  = v.require(bl, "tvl",      f"{loc}.baselines", float, positive=True)

    if decimals is not None and int(decimals) not in (6, 8, 18):
        v.err(loc, f"'asset_decimals' {decimals} is unusual — expected 6 (USDC/USDT), 8, or 18 (DAI/WETH)",
              "Verify the underlying vault asset's ERC-20 decimals")

    th = pool.get("thresholds") or {}
    aw  = float(th.get("apy_warn_pct",      3.5))
    ac  = float(th.get("apy_crit_pct",      2.5))
    bw  = float(th.get("base_apy_warn_pct", 2.0))
    bc  = float(th.get("base_apy_crit_pct", 1.0))
    tvw = float(th.get("tvl_warn_frac",     0.50))
    tvc = float(th.get("tvl_crit_frac",     0.25))

    if aw <= 0:
        v.err(f"{loc}.thresholds", f"'apy_warn_pct' must be > 0, got {aw}", "Set a positive APY floor, e.g. 3.5")
    if ac >= aw:
        v.err(f"{loc}.thresholds",
              f"'apy_crit_pct' ({ac}) must be less than 'apy_warn_pct' ({aw})",
              "Critical APY floor must be lower than warn floor")
    if bc >= bw:
        v.err(f"{loc}.thresholds",
              f"'base_apy_crit_pct' ({bc}) must be less than 'base_apy_warn_pct' ({bw})",
              "Critical base APY floor must be lower than warn floor")
    if not (0 < tvw <= 1):
        v.err(f"{loc}.thresholds", f"'tvl_warn_frac' must be in (0, 1], got {tvw}", "Use a decimal fraction, e.g. 0.50")
    if not (0 < tvc < tvw):
        v.err(f"{loc}.thresholds",
              f"'tvl_crit_frac' ({tvc}) must be in (0, tvl_warn_frac={tvw})",
              "Critical TVL fraction must be lower than warn fraction")

    if v.errors:
        return None

    return MorphoVaultCfg(
        name=pool.get("name", ""),
        vault_address=vault_addr,
        chain_id=int(chain_id),
        protocol_name=proto_n,
        asset_decimals=int(decimals),
        position_usd=pos_usd,
        net_apy_baseline=net_bl,
        base_apy_baseline=base_bl,
        tvl_baseline=tvl_bl,
        apy_warn_pct=aw,
        apy_crit_pct=ac,
        base_apy_warn_pct=bw,
        base_apy_crit_pct=bc,
        tvl_warn_frac=tvw,
        tvl_crit_frac=tvc,
    )


def _validate_hlp(pool: dict, idx: int, v: _Validator) -> Optional[HLPVaultCfg]:
    loc = f"pools[{idx}] '{pool.get('name', '?')}'"

    vault_addr = v.require(pool, "vault_address",  loc, str)
    proto_n    = v.require(pool, "protocol_name",  loc, str)
    pos_usd    = v.require(pool, "position_usd",   loc, float, positive=True)

    bl = pool.get("baselines") or {}
    if not isinstance(bl, dict):
        v.err(loc, "'baselines' must be a mapping", "Add apr and tvl under 'baselines:'")
        bl = {}
    apr_bl = v.require(bl, "apr", f"{loc}.baselines", float, positive=True)
    tvl_bl = v.require(bl, "tvl", f"{loc}.baselines", float, positive=True)

    th = pool.get("thresholds") or {}
    aw   = float(th.get("apr_warn_pct",   0.5))
    ac   = float(th.get("apr_crit_pct",   0.1))
    tvw  = float(th.get("tvl_warn_frac",  0.25))
    tvc  = float(th.get("tvl_crit_frac",  0.10))
    p24w = float(th.get("pnl_24h_warn",  -5_000.0))
    p24c = float(th.get("pnl_24h_crit", -50_000.0))

    if aw <= 0:
        v.err(f"{loc}.thresholds", f"'apr_warn_pct' must be > 0, got {aw}", "Set a positive APR floor, e.g. 0.5")
    if ac >= aw:
        v.err(f"{loc}.thresholds",
              f"'apr_crit_pct' ({ac}) must be less than 'apr_warn_pct' ({aw})",
              "Critical APR floor must be lower than warn floor")
    if not (0 < tvw <= 1):
        v.err(f"{loc}.thresholds", f"'tvl_warn_frac' must be in (0,1], got {tvw}", "Use a decimal fraction, e.g. 0.25")
    if not (0 < tvc < tvw):
        v.err(f"{loc}.thresholds",
              f"'tvl_crit_frac' ({tvc}) must be in (0, tvl_warn_frac={tvw})",
              "Critical TVL fraction must be lower than warn fraction")
    if p24w > 0:
        v.err(f"{loc}.thresholds", f"'pnl_24h_warn' must be <= 0 (it's a floor), got {p24w}",
              "Set a negative value, e.g. -5000.0")
    if p24c >= p24w:
        v.err(f"{loc}.thresholds",
              f"'pnl_24h_crit' ({p24c}) must be less than 'pnl_24h_warn' ({p24w})",
              "Critical PnL floor must be more negative than warn floor")

    if v.errors:
        return None

    return HLPVaultCfg(
        name=pool.get("name", ""),
        vault_address=vault_addr,
        protocol_name=proto_n,
        position_usd=pos_usd,
        apr_baseline=apr_bl,
        tvl_baseline=tvl_bl,
        apr_warn_pct=aw,
        apr_crit_pct=ac,
        tvl_warn_frac=tvw,
        tvl_crit_frac=tvc,
        pnl_24h_warn=p24w,
        pnl_24h_crit=p24c,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Top-level sentinel settings validator
# ─────────────────────────────────────────────────────────────────────────────

def _validate_settings(raw: dict, v: _Validator) -> Optional[SentinelSettings]:
    s = raw.get("sentinel") or {}
    if not isinstance(s, dict):
        v.err("sentinel", "Must be a mapping block", "Add a 'sentinel:' section at the top of the config")
        return None

    interval = v.require(s, "schedule_interval_hours", "sentinel", float, positive=True)
    if interval is not None and interval < 0.083:
        v.err("sentinel", f"'schedule_interval_hours' ({interval}) is below the minimum of 0.083 (5 minutes)",
              "Set a value >= 0.083 to avoid excessive API polling")

    log_dir = v.require(s, "log_dir", "sentinel", str)

    run_log  = s.get("run_log_filename",    "sentinel_runs.jsonl")
    alert_log = s.get("alerts_log_filename", "sentinel_alerts.jsonl")

    webhook = s.get("webhook_url")
    if webhook is not None and not isinstance(webhook, str):
        v.err("sentinel", f"'webhook_url' must be a string or null, got {type(webhook).__name__}",
              "Set webhook_url to a valid https:// URL or null")
        webhook = None
    if webhook and not _HTTPS_RE.match(webhook):
        v.err("sentinel", f"'webhook_url' must start with https://, got {webhook!r}",
              "Only HTTPS webhook URLs are supported for security")
        webhook = None

    if v.errors:
        return None

    return SentinelSettings(
        schedule_interval_hours=float(interval),
        log_dir=log_dir,
        run_log_filename=str(run_log),
        alerts_log_filename=str(alert_log),
        webhook_url=webhook,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Public interface
# ─────────────────────────────────────────────────────────────────────────────

def load_and_validate(config_path: str) -> SentinelConfig:
    """
    Load a YAML or JSON config file, validate all fields, and return a
    SentinelConfig object.

    Raises:
        FileNotFoundError  — config file does not exist
        ConfigValidationError — one or more fields fail validation (all errors
                                reported together in human-readable format)
    """
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"[CONFIG ERROR] Config file not found: {config_path}\n"
            f"  Create a config file based on sentinel_config.schema.yaml"
        )

    try:
        raw = _load_file(config_path)
    except Exception as exc:
        raise ConfigValidationError([
            f"Failed to parse config file '{config_path}': {exc}. "
            "Check that the file is valid YAML (or JSON)."
        ]) from exc

    if not isinstance(raw, dict):
        raise ConfigValidationError([
            f"Config file '{config_path}' must be a YAML/JSON object at the top level. "
            "Ensure the file starts with 'sentinel:' and 'pools:' keys."
        ])

    v = _Validator(config_path)

    # ── Validate settings ────────────────────────────────────────────────────
    settings = _validate_settings(raw, v)

    # ── Validate pool list ───────────────────────────────────────────────────
    raw_pools = raw.get("pools")
    if raw_pools is None:
        v.err("pools", "Required key 'pools' is missing",
              "Add a 'pools:' section listing at least one pool to monitor")
        v.raise_if_errors()

    if not isinstance(raw_pools, list):
        v.err("pools", "'pools' must be a list of pool entries",
              "Ensure 'pools:' is followed by a YAML list (each entry starts with '- name:')")
        v.raise_if_errors()

    if len(raw_pools) == 0:
        v.err("pools", "Pool list is empty — no positions to monitor",
              "Add at least one pool entry under 'pools:'")

    pendle_pools: list[PendlePoolCfg] = []
    morpho_vaults: list[MorphoVaultCfg] = []
    hlp_vaults: list[HLPVaultCfg] = []

    for idx, pool in enumerate(raw_pools):
        if not isinstance(pool, dict):
            v.err(f"pools[{idx}]", f"Pool entry must be a mapping, got {type(pool).__name__}",
                  "Each pool must start with 'name:', 'protocol:', etc.")
            continue

        # Skip disabled pools (no validation needed)
        if pool.get("enabled") is False:
            continue

        # Protocol is required for every pool
        proto = pool.get("protocol")
        if proto is None:
            v.err(f"pools[{idx}] '{pool.get('name', '?')}'",
                  "Required field 'protocol' is missing",
                  "Add 'protocol: pendle', 'protocol: morpho', or 'protocol: hlp'")
            continue

        if not isinstance(proto, str) or proto.lower() not in _KNOWN_PROTOCOLS:
            v.err(f"pools[{idx}] '{pool.get('name', '?')}'",
                  f"Unknown protocol {proto!r}. Must be one of: {sorted(_KNOWN_PROTOCOLS)}",
                  f"Set 'protocol' to one of: {', '.join(sorted(_KNOWN_PROTOCOLS))}")
            continue

        proto = proto.lower()

        # Name is required for all pools
        if not pool.get("name"):
            v.err(f"pools[{idx}]", "Required field 'name' is missing or empty",
                  "Add a descriptive 'name:' to identify this pool in logs")

        if proto == "pendle":
            cfg = _validate_pendle(pool, idx, v)
            if cfg:
                pendle_pools.append(cfg)
        elif proto == "morpho":
            cfg = _validate_morpho(pool, idx, v)
            if cfg:
                morpho_vaults.append(cfg)
        elif proto == "hlp":
            cfg = _validate_hlp(pool, idx, v)
            if cfg:
                hlp_vaults.append(cfg)

    # ── Check at least one enabled pool survived validation ──────────────────
    total = len(pendle_pools) + len(morpho_vaults) + len(hlp_vaults)
    if total == 0 and not v.errors:
        v.err("pools", "No enabled pools remain after validation",
              "Ensure at least one pool has 'enabled: true' (or omit 'enabled')")

    v.raise_if_errors()

    return SentinelConfig(
        settings=settings,
        pendle_pools=pendle_pools,
        morpho_vaults=morpho_vaults,
        hlp_vaults=hlp_vaults,
        source_path=config_path,
    )


def print_config_summary(cfg: SentinelConfig) -> None:
    """Print a human-readable summary of a validated config."""
    s = cfg.settings
    W = 72
    print(f"\n{'─' * W}")
    print(f"  CONFIG: {os.path.basename(cfg.source_path)}")
    print(f"{'─' * W}")
    print(f"  Interval : {s.schedule_interval_hours}h")
    print(f"  Log dir  : {s.log_dir}")
    print(f"  Pools    : {cfg.total_pools} enabled")
    if cfg.pendle_pools:
        for p in cfg.pendle_pools:
            print(f"    [Pendle] {p.name}  pos=${p.position_usd:,.0f}  "
                  f"chain={p.chain_id}  maturity={p.maturity.date()}")
    if cfg.morpho_vaults:
        for m in cfg.morpho_vaults:
            print(f"    [Morpho] {m.name}  pos=${m.position_usd:,.0f}")
    if cfg.hlp_vaults:
        for h in cfg.hlp_vaults:
            print(f"    [HLP]    {h.name}  pos=${h.position_usd:,.0f}")
    print(f"{'─' * W}\n")
