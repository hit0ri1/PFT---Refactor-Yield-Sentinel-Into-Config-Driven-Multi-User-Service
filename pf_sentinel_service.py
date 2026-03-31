#!/usr/bin/env python3
"""
pf_sentinel_service.py
──────────────────────
Post Fiat Yield Sentinel — Config-Driven Service Entry Point

Reads a YAML config file, validates it, dynamically instantiates only the
adapters specified in the config, and runs the full Sentinel pipeline using
per-pool thresholds from the config rather than hardcoded values.

Usage:
  python pf_sentinel_service.py --config configs/full_4pool.yaml
  python pf_sentinel_service.py --config configs/minimal_2pool.yaml --fixture
  python pf_sentinel_service.py --config configs/full_4pool.yaml --daemon
  python pf_sentinel_service.py --validate-only --config my_config.yaml

The underlying adapter library (pf_pendle_live_adapter.py) is unchanged and
remains importable as a standalone module. This file is a pure orchestration
layer that drives it from external config.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

# ── Import adapter library ────────────────────────────────────────────────────
try:
    from pf_pendle_live_adapter import (
        PendlePoolConfig,
        MorphoVaultConfig,
        HLPVaultConfig,
        PendlePoolAdapter,
        MorphoVaultAdapter,
        HLPVaultAdapter,
        PositionHealth,
        AlertPayload,
        evaluate_thresholds,
        evaluate_morpho_thresholds,
        evaluate_hlp_thresholds,
        FIXTURES,
        MORPHO_FIXTURES,
        HLP_FIXTURES,
        _parse_market,
        _preflight_check,
        _build_run_log_entry,
        _build_alert_log_entries,
        _append_jsonl,
        _print_console_report,
    )
except ImportError as exc:
    print(f"[ERROR] Cannot import pf_pendle_live_adapter: {exc}")
    print("  Ensure pf_pendle_live_adapter.py is in the same directory.")
    sys.exit(1)

from pf_sentinel_config import (
    SentinelConfig,
    PendlePoolCfg,
    MorphoVaultCfg,
    HLPVaultCfg,
    ConfigValidationError,
    load_and_validate,
    print_config_summary,
)

log = logging.getLogger("pf.sentinel.service")


# ─────────────────────────────────────────────────────────────────────────────
# Config → adapter dataclass converters
# ─────────────────────────────────────────────────────────────────────────────

def _pendle_cfg_from_config(c: PendlePoolCfg) -> PendlePoolConfig:
    """Convert a validated PendlePoolCfg → PendlePoolConfig (adapter dataclass)."""
    return PendlePoolConfig(
        name                     = c.name,
        pool_id                  = c.pool_id,
        chain_id                 = c.chain_id,
        protocol                 = c.protocol_name,
        maturity                 = c.maturity,
        position_usd             = c.position_usd,
        apy_baseline             = c.apy_baseline,
        tvl_baseline             = c.tvl_baseline,
        underlying_baseline      = c.underlying_baseline,
        pendle_emission_baseline = c.pendle_emission_baseline,
        pendle_trailing_est      = c.pendle_trailing_est,
        pendle_drift_warn_pct    = c.pendle_drift_warn_pct,
        pendle_drift_critical_pct= c.pendle_drift_critical_pct,
        maturity_warn_days       = c.maturity_warn_days,
        maturity_critical_days   = c.maturity_critical_days,
        liquidity_warn_usd       = c.liquidity_warn_usd,
        liquidity_critical_usd   = c.liquidity_critical_usd,
        tvl_conservative_factor  = c.tvl_conservative_factor,
    )


def _morpho_cfg_from_config(c: MorphoVaultCfg) -> MorphoVaultConfig:
    """Convert a validated MorphoVaultCfg → MorphoVaultConfig (adapter dataclass)."""
    return MorphoVaultConfig(
        name               = c.name,
        vault_address      = c.vault_address,
        chain_id           = c.chain_id,
        protocol           = c.protocol_name,
        asset_decimals     = c.asset_decimals,
        position_usd       = c.position_usd,
        net_apy_baseline   = c.net_apy_baseline,
        base_apy_baseline  = c.base_apy_baseline,
        tvl_baseline       = c.tvl_baseline,
        apy_warn_pct       = c.apy_warn_pct,
        apy_crit_pct       = c.apy_crit_pct,
        base_apy_warn_pct  = c.base_apy_warn_pct,
        base_apy_crit_pct  = c.base_apy_crit_pct,
        tvl_warn_frac      = c.tvl_warn_frac,
        tvl_crit_frac      = c.tvl_crit_frac,
    )


def _hlp_cfg_from_config(c: HLPVaultCfg) -> HLPVaultConfig:
    """Convert a validated HLPVaultCfg → HLPVaultConfig (adapter dataclass)."""
    return HLPVaultConfig(
        name          = c.name,
        vault_address = c.vault_address,
        protocol      = c.protocol_name,
        position_usd  = c.position_usd,
        apr_baseline  = c.apr_baseline,
        tvl_baseline  = c.tvl_baseline,
        apr_warn_pct  = c.apr_warn_pct,
        apr_crit_pct  = c.apr_crit_pct,
        tvl_warn_frac = c.tvl_warn_frac,
        tvl_crit_frac = c.tvl_crit_frac,
        pnl_24h_warn  = c.pnl_24h_warn,
        pnl_24h_crit  = c.pnl_24h_crit,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Config-driven UnifiedSentinel
# ─────────────────────────────────────────────────────────────────────────────

class ConfigDrivenSentinel:
    """
    Orchestrates all adapters specified in a SentinelConfig object.
    Equivalent to UnifiedSentinel but driven by external config rather than
    hardcoded pool definitions.
    """

    def __init__(self, cfg: SentinelConfig) -> None:
        self.cfg = cfg

        # Build adapter + config pairs from the validated config
        self.pendle_pairs = [
            (PendlePoolAdapter(_pendle_cfg_from_config(c)), _pendle_cfg_from_config(c))
            for c in cfg.pendle_pools
        ]
        self.morpho_pairs = [
            (MorphoVaultAdapter(_morpho_cfg_from_config(c)), _morpho_cfg_from_config(c))
            for c in cfg.morpho_vaults
        ]
        self.hlp_pairs = [
            (HLPVaultAdapter(_hlp_cfg_from_config(c)), _hlp_cfg_from_config(c))
            for c in cfg.hlp_vaults
        ]

    async def run(self) -> dict[str, Any]:
        all_tasks = (
            [adapter.fetch() for adapter, _ in self.pendle_pairs] +
            [adapter.fetch() for adapter, _ in self.morpho_pairs] +
            [adapter.fetch() for adapter, _ in self.hlp_pairs]
        )
        healths = await asyncio.gather(*all_tasks, return_exceptions=False)

        results:    list[dict] = []
        all_alerts: list[AlertPayload] = []
        total_value = 0.0

        n_pendle = len(self.pendle_pairs)
        n_morpho = len(self.morpho_pairs)

        for i, health in enumerate(healths):
            if i < n_pendle:
                _, adapter_cfg = self.pendle_pairs[i]
                alerts = evaluate_thresholds(health, adapter_cfg)
                source = "Pendle"
            elif i < n_pendle + n_morpho:
                _, adapter_cfg = self.morpho_pairs[i - n_pendle]
                alerts = evaluate_morpho_thresholds(health, adapter_cfg)
                source = "Morpho"
            else:
                _, adapter_cfg = self.hlp_pairs[i - n_pendle - n_morpho]
                alerts = evaluate_hlp_thresholds(health, adapter_cfg)
                source = "HLP"

            all_alerts.extend(alerts)
            total_value += health.position_value_usd

            results.append({
                "source":         source,
                "pool_name":      health.pool_name,
                "protocol":       health.extra.get("protocol", ""),
                "chain_id":       health.extra.get("chain_id"),
                "is_stale":       health.is_stale,
                "position_usd":   health.position_value_usd,
                "apy_current":    health.apy_current,
                "tvl_usd":        health.tvl_usd,
                "extra":          health.extra,
                "alerts_fired":   [a.signal_type for a in alerts],
                "alert_payloads": [json.loads(a.to_json()) for a in alerts],
                "maturity": {
                    "date":             health.maturity_dt.date().isoformat() if health.maturity_dt else None,
                    "days_to_maturity": round(health.days_to_maturity, 1) if health.days_to_maturity else None,
                },
                # Include per-pool threshold config in the run log for auditability
                "threshold_config": _extract_threshold_config(adapter_cfg),
            })

        severity_rank = {"CRITICAL": 3, "WARNING": 2, "INFO": 1}
        overall = "OK"
        if all_alerts:
            top     = max(all_alerts, key=lambda a: severity_rank.get(a.severity, 0))
            overall = top.severity

        return {
            "schema":              "pf-sentinel-run-v3",
            "config_file":         os.path.basename(self.cfg.source_path),
            "produced_at":         datetime.now(timezone.utc).isoformat(),
            "overall_severity":    overall,
            "positions_monitored": len(results),
            "alerts_total":        len(all_alerts),
            "total_position_usd":  total_value,
            "positions":           results,
        }


def _extract_threshold_config(adapter_cfg) -> dict:
    """Extract the threshold values used for this pool into the run log."""
    if isinstance(adapter_cfg, PendlePoolConfig):
        return {
            "pendle_drift_warn_pct":     adapter_cfg.pendle_drift_warn_pct,
            "pendle_drift_critical_pct": adapter_cfg.pendle_drift_critical_pct,
            "maturity_warn_days":        adapter_cfg.maturity_warn_days,
            "liquidity_warn_usd":        adapter_cfg.liquidity_warn_usd,
        }
    elif isinstance(adapter_cfg, MorphoVaultConfig):
        return {
            "apy_warn_pct":      adapter_cfg.apy_warn_pct,
            "apy_crit_pct":      adapter_cfg.apy_crit_pct,
            "base_apy_warn_pct": adapter_cfg.base_apy_warn_pct,
            "tvl_warn_frac":     adapter_cfg.tvl_warn_frac,
        }
    elif isinstance(adapter_cfg, HLPVaultConfig):
        return {
            "apr_warn_pct":  adapter_cfg.apr_warn_pct,
            "tvl_warn_frac": adapter_cfg.tvl_warn_frac,
            "pnl_24h_warn":  adapter_cfg.pnl_24h_warn,
        }
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# Config-aware preflight check
# ─────────────────────────────────────────────────────────────────────────────

def _config_preflight(cfg: SentinelConfig) -> None:
    """
    Run preflight connectivity checks against only the API endpoints
    required by the pools specified in the config.
    Falls through to sys.exit(1) if any endpoint is unreachable (matching
    the behaviour of the original _preflight_check).
    """
    import urllib.request
    import urllib.error

    _API_BASE       = "https://api-v2.pendle.finance/core/v1"
    _MORPHO_URL     = "https://app.morpho.org/api/graphql"
    _HLP_URL        = "https://api-ui.hyperliquid.xyz/info"
    _MORPHO_OP      = "GetVaultPerformanceApy"
    _MORPHO_PREFLIGHT_Q = (
        "query GetVaultPerformanceApy($address: String!, $chainId: Int!) "
        "{ vaultByAddress(address: $address, chainId: $chainId) { address } }"
    )

    checks = []
    seen_chains: set[tuple] = set()

    # One preflight check per unique (chain_id, pool_id) Pendle pool
    for p in cfg.pendle_pools:
        key = (p.chain_id, p.pool_id)
        if key not in seen_chains:
            seen_chains.add(key)
            checks.append({
                "name":    f"Pendle API — {p.name}",
                "method":  "GET",
                "url":     f"{_API_BASE}/{p.chain_id}/markets/{p.pool_id}",
                "headers": {"Accept": "application/json", "User-Agent": "pf-yield-sentinel/1.0"},
                "data":    None,
                "morpho":  False,
            })

    # One preflight per unique Morpho vault
    seen_morpho: set[str] = set()
    for m in cfg.morpho_vaults:
        if m.vault_address.lower() not in seen_morpho:
            seen_morpho.add(m.vault_address.lower())
            checks.append({
                "name":   f"Morpho API — {m.name}",
                "method": "POST",
                "url":    _MORPHO_URL,
                "headers": {
                    "Content-Type":             "application/json",
                    "x-apollo-operation-name":  _MORPHO_OP,
                    "apollo-require-preflight": "true",
                    "Accept":                   "application/json",
                    "Origin":                   "https://app.morpho.org",
                    "Referer":                  "https://app.morpho.org/",
                    "User-Agent":               "Mozilla/5.0",
                },
                "data": json.dumps({
                    "operationName": _MORPHO_OP,
                    "variables": {"address": m.vault_address, "chainId": m.chain_id},
                    "query": _MORPHO_PREFLIGHT_Q,
                }).encode("utf-8"),
                "morpho": True,
            })

    # One preflight per unique HLP vault
    seen_hlp: set[str] = set()
    for h in cfg.hlp_vaults:
        if h.vault_address.lower() not in seen_hlp:
            seen_hlp.add(h.vault_address.lower())
            checks.append({
                "name":    f"Hyperliquid API — {h.name}",
                "method":  "POST",
                "url":     _HLP_URL,
                "headers": {"Content-Type": "application/json", "User-Agent": "pf-yield-sentinel/1.0"},
                "data":    json.dumps({"type": "vaultDetails", "vaultAddress": h.vault_address}).encode("utf-8"),
                "morpho":  False,
            })

    W = 76
    print(f"\n{'─' * W}")
    print("  PREFLIGHT CONNECTIVITY CHECK")
    print(f"{'─' * W}")

    all_ok = True
    for chk in checks:
        try:
            req = urllib.request.Request(
                chk["url"], data=chk["data"], headers=chk["headers"], method=chk["method"]
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                status = resp.status
                body   = resp.read(256).decode("utf-8", errors="replace").strip()
            if not body.startswith("{"):
                raise ValueError(f"Unexpected response: {body[:80]}")
            print(f"  ✓  {chk['name']:<52}  HTTP {status}  OK")
        except urllib.error.HTTPError as exc:
            if chk["morpho"]:
                try:
                    body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    body = ""
                if "PersistedQueryNotFound" in body or "complexity" in body.lower():
                    print(f"  ⚠  {chk['name']:<52}  HTTP {exc.code}  SERVER UP")
                    continue
            print(f"  ✗  {chk['name']:<52}  HTTP {exc.code}  FAILED")
            all_ok = False
        except urllib.error.URLError as exc:
            print(f"  ✗  {chk['name']:<52}  NETWORK ERROR: {exc.reason}")
            all_ok = False
        except Exception as exc:
            print(f"  ✗  {chk['name']:<52}  ERROR: {exc}")
            all_ok = False

    print(f"{'─' * W}")
    if not all_ok:
        print("\n  SENTINEL ABORTED — one or more endpoints are unreachable.")
        print("  Use --fixture to run with cached data and bypass this check.\n")
        sys.exit(1)
    print("  All endpoints reachable — starting sentinel.\n")


# ─────────────────────────────────────────────────────────────────────────────
# Fixture patching for --fixture mode
# ─────────────────────────────────────────────────────────────────────────────

def _patch_fixture_mode(cfg: SentinelConfig) -> None:
    """Monkey-patch all adapters to use fixture data, keyed by pool/vault address."""

    async def _pendle_patched(self):
        log.info("[Pendle:%s] --fixture mode", self.cfg.protocol)
        fixture = FIXTURES.get(self.cfg.pool_id, {})
        return _parse_market(fixture, self.cfg), True

    async def _morpho_patched(self):
        log.info("[Morpho:%s] --fixture mode", self.cfg.protocol)
        key     = self.cfg.vault_address.lower()
        fixture = MORPHO_FIXTURES.get(key, {})
        vault   = fixture.get("vaultByAddress", {})
        return self._parse_vault(vault), True

    async def _hlp_patched(self):
        log.info("[HLP] --fixture mode")
        key     = self.cfg.vault_address.lower()
        fixture = HLP_FIXTURES.get(key, {})
        return fixture, True

    PendlePoolAdapter._fetch_with_fallback = _pendle_patched
    MorphoVaultAdapter._fetch_with_fallback = _morpho_patched
    HLPVaultAdapter._fetch_with_fallback = _hlp_patched


# ─────────────────────────────────────────────────────────────────────────────
# Core run function — config-aware version of run_sentinel_once()
# ─────────────────────────────────────────────────────────────────────────────

def run_from_config(
    cfg:            SentinelConfig,
    force_fixture:  bool = False,
    skip_preflight: bool = False,
    quiet:          bool = False,
) -> dict:
    """
    Execute one full sentinel cycle driven by a SentinelConfig object.

    Writes logs to the paths specified in cfg.settings. Always returns the
    run entry dict — even on failure.
    """
    s = cfg.settings
    log_dir       = s.log_dir
    run_log_path  = os.path.join(log_dir, s.run_log_filename)
    alerts_path   = os.path.join(log_dir, s.alerts_log_filename)
    os.makedirs(log_dir, exist_ok=True)

    run_id  = uuid.uuid4().hex
    t_start = time.monotonic()
    errors: list[str] = []
    report: dict      = {}

    log.info("[Service] run_id=%s  config=%s  fixture=%s",
             run_id, os.path.basename(cfg.source_path), force_fixture)

    try:
        if not force_fixture and not skip_preflight:
            _config_preflight(cfg)

        if force_fixture:
            _patch_fixture_mode(cfg)

        sentinel = ConfigDrivenSentinel(cfg)
        report   = asyncio.run(sentinel.run())
        status   = "success"

    except SystemExit:
        errors.append("Preflight connectivity check failed — one or more endpoints unreachable.")
        status = "failure"
        report = {
            "schema":              "pf-sentinel-run-v3",
            "config_file":         os.path.basename(cfg.source_path),
            "produced_at":         datetime.now(timezone.utc).isoformat(),
            "overall_severity":    "FAILURE",
            "positions_monitored": 0,
            "alerts_total":        0,
            "total_position_usd":  0.0,
            "positions":           [],
        }
    except Exception as exc:
        errors.append(f"{type(exc).__name__}: {exc}")
        status = "partial_failure"
        log.error("[Service] Unhandled error: %s", exc, exc_info=True)
        if not report:
            report = {
                "schema":              "pf-sentinel-run-v3",
                "config_file":         os.path.basename(cfg.source_path),
                "produced_at":         datetime.now(timezone.utc).isoformat(),
                "overall_severity":    "FAILURE",
                "positions_monitored": 0,
                "alerts_total":        0,
                "total_position_usd":  0.0,
                "positions":           [],
            }

    duration      = time.monotonic() - t_start
    run_entry     = _build_run_log_entry(run_id, report, duration, status, errors)
    alert_entries = _build_alert_log_entries(run_id, report)

    # Stamp config file name into run entry for traceability
    run_entry["config_file"] = os.path.basename(cfg.source_path)

    _append_jsonl(run_log_path, run_entry)
    for ae in alert_entries:
        ae["config_file"] = os.path.basename(cfg.source_path)
        _append_jsonl(alerts_path, ae)

    # Optional webhook fan-out
    if s.webhook_url and alert_entries:
        _send_webhook(s.webhook_url, alert_entries)

    log.info(
        "[Service] run_id=%s  config=%s  status=%s  severity=%s  "
        "alerts=%d  duration=%.1fs  run_log=%s  alerts_log=%s",
        run_id, os.path.basename(cfg.source_path),
        status, run_entry["overall_severity"],
        run_entry["alerts_total"], duration,
        run_log_path, alerts_path,
    )

    if not quiet and status != "failure":
        _print_console_report(report, force_fixture)

    return run_entry


def _send_webhook(url: str, alert_entries: list[dict]) -> None:
    """POST alert entries to the configured webhook URL. Non-fatal on failure."""
    import urllib.request
    try:
        payload = json.dumps({"alerts": alert_entries}, default=str).encode("utf-8")
        req = urllib.request.Request(
            url, data=payload,
            headers={"Content-Type": "application/json", "User-Agent": "pf-yield-sentinel/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            log.info("[Service] Webhook delivered — HTTP %s", resp.status)
    except Exception as exc:
        log.warning("[Service] Webhook delivery failed (non-fatal): %s", exc)


# ─────────────────────────────────────────────────────────────────────────────
# Daemon loop
# ─────────────────────────────────────────────────────────────────────────────

def _run_daemon(cfg: SentinelConfig, quiet: bool) -> None:
    import signal
    interval_sec   = cfg.settings.schedule_interval_hours * 3600
    shutdown_flag  = {"stop": False}

    def _handle_signal(signum, frame):
        log.info("[Daemon] Signal %s received — shutting down.", signum)
        shutdown_flag["stop"] = True

    signal.signal(signal.SIGINT,  _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    log.info("[Daemon] Config=%s  interval=%.1fh  log_dir=%s",
             os.path.basename(cfg.source_path),
             cfg.settings.schedule_interval_hours,
             cfg.settings.log_dir)

    first_run = True
    while not shutdown_flag["stop"]:
        t0 = time.monotonic()
        try:
            run_from_config(cfg, skip_preflight=not first_run, quiet=quiet)
        except Exception as exc:
            log.error("[Daemon] Unexpected error (cycle will retry): %s", exc, exc_info=True)
        first_run = False

        if shutdown_flag["stop"]:
            break

        elapsed   = time.monotonic() - t0
        sleep_sec = max(0.0, interval_sec - elapsed)
        log.info("[Daemon] Next run in %.1fh", sleep_sec / 3600)
        slept = 0.0
        while slept < sleep_sec and not shutdown_flag["stop"]:
            chunk = min(30.0, sleep_sec - slept)
            time.sleep(chunk)
            slept += chunk

    log.info("[Daemon] Shutdown complete.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args():
    p = argparse.ArgumentParser(
        prog="pf_sentinel_service",
        description="Post Fiat Yield Sentinel — config-driven service.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single live run using a config file:
  python pf_sentinel_service.py --config configs/full_4pool.yaml

  # Validate config without running:
  python pf_sentinel_service.py --config configs/full_4pool.yaml --validate-only

  # Run with fixture data (no network):
  python pf_sentinel_service.py --config configs/minimal_2pool.yaml --fixture

  # Persistent daemon (interval from config):
  python pf_sentinel_service.py --config configs/full_4pool.yaml --daemon

  # Quiet mode (suppress console, logs still written):
  python pf_sentinel_service.py --config configs/full_4pool.yaml --daemon --quiet
""",
    )
    p.add_argument("--config", required=True, metavar="FILE",
                   help="Path to YAML or JSON config file (see sentinel_config.schema.yaml)")
    p.add_argument("--fixture", action="store_true",
                   help="Use fixture (cached) data instead of live API calls")
    p.add_argument("--daemon",  action="store_true",
                   help="Run as persistent daemon (interval from config's schedule_interval_hours)")
    p.add_argument("--quiet",   action="store_true",
                   help="Suppress human-readable console output")
    p.add_argument("--validate-only", action="store_true",
                   help="Validate the config file and print a summary, then exit")
    return p.parse_args()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)-8s] %(name)s - %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%SZ",
    )

    args = _parse_args()

    # ── Load and validate config ──────────────────────────────────────────────
    try:
        cfg = load_and_validate(args.config)
    except FileNotFoundError as exc:
        print(exc)
        sys.exit(1)
    except ConfigValidationError as exc:
        print(exc)
        sys.exit(1)

    print_config_summary(cfg)

    if args.validate_only:
        print(f"  Config is valid — {cfg.total_pools} pool(s) enabled.\n")
        sys.exit(0)

    # ── Run ───────────────────────────────────────────────────────────────────
    if args.daemon:
        _run_daemon(cfg, quiet=args.quiet)
    else:
        run_from_config(cfg, force_fixture=args.fixture, quiet=args.quiet)
