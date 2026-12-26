#!/usr/bin/env python3
"""Occupancy gate for self-hosted ROCm GitHub Actions runners.

Development work on a shared Lucebox has priority over CI. GitHub Actions cannot
see whether a developer is actively using a box's GPUs or CPU, so an online
runner keeps receiving jobs even while the box is busy. This daemon bridges that
gap:

- When external work is detected (a non-CI process holding /dev/kfd, an active
  interactive terminal session, or a sustained non-CI user CPU job) and no CI
  job is currently running (no Runner.Worker in the runner unit's cgroup), the
  gate stops the runner systemd service. GitHub sees the runner go offline
  within seconds and routes jobs to another free box in the pool instead.
- While a CI job IS running (or if the runner's cgroup cannot be verified), the
  gate never stops the runner service; mid-job GPU preemption is handled cleanly
  by .github/ci/box_step.sh, and the gate stops the runner immediately after the
  job completes if the box is still busy.
- Once the box stays continuously free for --quiet-seconds (default 120 s) and
  no worker is running, the gate starts the runner systemd service again.

Note on GitHub Actions broker dispatch race: actions/runner has no local
"drain without stopping" API, so stopping the idle listener via SIGTERM->SIGINT
is the only mechanism to go offline between jobs. apply() re-verifies cgroup
readability and worker absence immediately before invoking `systemctl stop`.

Installed to /usr/local/sbin/lucebox-runner-gate (root:root 0755) and run by
lucebox-ci-gate.service. Stdlib only; no GitHub credentials required.
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Match .github/ci/box_step.sh: rocm-smi / amd-smi open /dev/kfd to query or
# watch events without using GPU compute or memory.
SMI_MONITOR_RE = re.compile(
    r"^[^ ]*python[0-9.]* ([^ ]*/)?(rocm-smi|amd-smi|rocm_smi\.py|amdsmi_cli\.py) "
)
# Ignore the 30-second fleet telemetry collector cron so it never flaps the gate.
TELEMETRY_CMD_RE = re.compile(r"(?:^|/)(?:push_lucebox_status\.sh)(?:\s|$)")
IDLE_HHMM_RE = re.compile(r"^(\d+):(\d{2})$")
DEAD_STATES = frozenset({"Z", "X", "x"})


@dataclass(frozen=True)
class ProcInfo:
    pid: int
    ppid: int
    uid: int
    state: str
    cpu_ticks: int
    cmdline: str


@dataclass(frozen=True)
class HostState:
    runner_active: bool
    worker_running: bool
    kfd_busy: list[str]
    interactive_busy: list[str]
    cpu_busy: list[str]
    cgroup_ok: bool = True


@dataclass
class GateConfig:
    quiet_seconds: float = 120.0
    interactive_idle_seconds: int = 600
    cpu_pct_threshold: float = 25.0
    cpu_debounce_polls: int = 2


@dataclass
class GateDecision:
    action: str  # "start" | "stop" | "noop"
    reason: str


@dataclass
class GateController:
    """Pure state machine deciding when to start or stop the runner unit."""

    config: GateConfig = field(default_factory=GateConfig)
    free_since: float | None = None
    consecutive_cpu_busy: int = 0
    was_busy: bool = False

    def step(self, state: HostState, now: float) -> GateDecision:
        debounce = max(1, self.config.cpu_debounce_polls)
        if state.cpu_busy:
            self.consecutive_cpu_busy += 1
        else:
            self.consecutive_cpu_busy = 0

        reasons: list[str] = []
        if state.kfd_busy:
            reasons.append("kfd: " + ", ".join(state.kfd_busy[:3]))
        if state.interactive_busy:
            reasons.append("interactive: " + ", ".join(state.interactive_busy[:3]))
        if state.cpu_busy and self.consecutive_cpu_busy >= debounce:
            reasons.append("cpu: " + ", ".join(state.cpu_busy[:3]))

        if reasons:
            self.free_since = None
            self.was_busy = True
            summary = "; ".join(reasons)
            if state.worker_running:
                return GateDecision(
                    "noop",
                    f"box busy ({summary}), waiting for active CI job to finish before pausing",
                )
            if state.runner_active and not state.cgroup_ok:
                return GateDecision(
                    "noop",
                    f"box busy ({summary}), but runner cgroup unreadable; refusing to stop",
                )
            if state.runner_active:
                return GateDecision("stop", f"box busy ({summary}); pausing idle runner")
            return GateDecision("noop", f"box busy ({summary}); runner already paused")

        if state.worker_running:
            self.free_since = None
            return GateDecision("noop", "box free; CI job still running")

        if self.free_since is None:
            self.free_since = now

        if state.runner_active:
            self.was_busy = False
            return GateDecision("noop", "box free; runner active")

        elapsed = now - self.free_since
        if elapsed >= self.config.quiet_seconds:
            self.was_busy = False
            return GateDecision(
                "start",
                f"box free for {int(elapsed)}s (>= {int(self.config.quiet_seconds)}s); resuming runner",
            )
        remaining = int(self.config.quiet_seconds - elapsed)
        return GateDecision(
            "noop",
            f"box free; waiting {remaining}s quiet window before resuming runner",
        )


def parse_who_active_users(who_output: str, max_idle_seconds: int) -> list[str]:
    """Return sorted usernames with recent interactive input from `who -u` output.

    Matches lucebox_website/scripts/push_lucebox_status.sh:
    - "." means activity within the last minute -> active
    - "HH:MM" with MM < 60 and total seconds <= max_idle_seconds -> active
    - "old", "?", or anything else (e.g. persistent rex sessions) -> not active
    """
    active: set[str] = set()
    for raw_line in who_output.splitlines():
        fields = raw_line.split()
        if len(fields) < 5:
            continue
        user = fields[0]
        idle = fields[4].strip().lower()
        if not idle or idle == ".":
            active.add(user)
            continue
        match = IDLE_HHMM_RE.fullmatch(idle)
        if not match:
            continue
        hours, minutes = int(match.group(1)), int(match.group(2))
        if minutes >= 60:
            continue
        if hours * 3600 + minutes * 60 <= max_idle_seconds:
            active.add(user)
    return sorted(active)


def read_proc_info(proc_root: Path, pid: int) -> ProcInfo | None:
    pdir = proc_root / str(pid)
    try:
        stat_text = (pdir / "stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    rparen = stat_text.rfind(")")
    if rparen < 0:
        return None
    rest = stat_text[rparen + 2 :].split()
    if len(rest) < 13:
        return None
    state = rest[0]
    try:
        ppid = int(rest[1])
        utime = int(rest[11])
        stime = int(rest[12])
    except ValueError:
        return None

    uid = -1
    try:
        for line in (pdir / "status").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("Uid:"):
                uid = int(line.split()[1])
                break
    except (OSError, ValueError, IndexError):
        return None

    try:
        raw_cmd = (pdir / "cmdline").read_bytes()
    except OSError:
        return None
    cmdline = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="replace").strip()
    return ProcInfo(
        pid=pid,
        ppid=ppid,
        uid=uid,
        state=state,
        cpu_ticks=utime + stime,
        cmdline=cmdline,
    )


def scan_procs(proc_root: Path) -> dict[int, ProcInfo]:
    procs: dict[int, ProcInfo] = {}
    try:
        entries = list(proc_root.iterdir())
    except OSError:
        return procs
    for entry in entries:
        if not entry.name.isdigit():
            continue
        info = read_proc_info(proc_root, int(entry.name))
        if info is not None and info.state not in DEAD_STATES:
            procs[info.pid] = info
    return procs


def read_cgroup_pids(cgroup_root: Path, control_group: str) -> tuple[set[int], bool]:
    """Read all PIDs in a systemd unit's cgroup subtree.

    Returns (pids, ok). When ok is False, callers must treat runner worker
    membership as unknown rather than empty so an active job is never stopped.
    """
    rel = control_group.strip().lstrip("/")
    if not rel:
        return set(), False
    cg_dir = cgroup_root / rel
    root_procs = cg_dir / "cgroup.procs"
    if not cg_dir.is_dir() or not root_procs.is_file():
        return set(), False
    pids: set[int] = set()
    try:
        files = [root_procs, *cg_dir.rglob("cgroup.procs")]
    except OSError:
        return set(), False
    seen: set[Path] = set()
    read_any = False
    for path in files:
        if path in seen:
            continue
        seen.add(path)
        try:
            for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
                line = line.strip()
                if line.isdigit():
                    pids.add(int(line))
            read_any = True
        except OSError:
            if path == root_procs:
                return set(), False
            continue
    return pids, read_any


def has_ancestor_matching(
    pid: int, procs: dict[int, ProcInfo], predicate_pids: set[int]
) -> bool:
    seen: set[int] = set()
    cur = pid
    while cur > 1 and cur not in seen:
        if cur in predicate_pids:
            return True
        seen.add(cur)
        info = procs.get(cur)
        if info is None:
            break
        cur = info.ppid
    return False


def detect_kfd_busy(
    kfd_root: Path,
    procs: dict[int, ProcInfo],
    runner_pids: set[int],
    proc_root: Path,
) -> list[str]:
    """Return descriptions of live non-runner, non-monitor GPU processes."""
    if not kfd_root.is_dir():
        return []
    busy: list[str] = []
    try:
        entries = sorted(kfd_root.iterdir())
    except OSError:
        return busy
    for entry in entries:
        if not entry.is_dir() or not entry.name.isdigit():
            continue
        pid = int(entry.name)
        info = procs.get(pid)
        if info is None or info.state in DEAD_STATES:
            continue
        if pid in runner_pids or has_ancestor_matching(pid, procs, runner_pids):
            continue
        if SMI_MONITOR_RE.search(info.cmdline):
            continue
        # Re-check liveness after classification to avoid async KFD teardown races.
        recheck = read_proc_info(proc_root, pid)
        if recheck is None or recheck.state in DEAD_STATES:
            continue
        label = (info.cmdline.split()[0] if info.cmdline else "unknown").rsplit("/", 1)[-1]
        busy.append(f"pid={pid}({label})")
    return busy


def detect_worker_running(procs: dict[int, ProcInfo], runner_pids: set[int]) -> bool:
    for pid in runner_pids:
        info = procs.get(pid)
        if info is not None and info.state not in DEAD_STATES and "Runner.Worker" in info.cmdline:
            return True
    return False


def detect_any_worker_running(procs: dict[int, ProcInfo]) -> bool:
    """Fallback scan across all live processes when the unit cgroup is unavailable."""
    return any(
        info.state not in DEAD_STATES and "Runner.Worker" in info.cmdline
        for info in procs.values()
    )


def detect_cpu_busy(
    procs: dict[int, ProcInfo],
    prev_ticks: dict[int, int],
    dt_seconds: float,
    clk_tck: int,
    runner_pids: set[int],
    gate_pid: int,
    cpu_pct_threshold: float,
) -> list[str]:
    """Return non-runner user processes (uid >= 1000) exceeding cpu_pct_threshold."""
    if dt_seconds <= 0 or clk_tck <= 0:
        return []
    ignored_roots = {gate_pid} | {
        pid for pid, info in procs.items() if TELEMETRY_CMD_RE.search(info.cmdline)
    }
    busy: list[str] = []
    for pid, info in procs.items():
        if info.uid < 1000 or info.uid == 65534:
            continue
        if pid in runner_pids or has_ancestor_matching(pid, procs, runner_pids):
            continue
        if pid in ignored_roots or has_ancestor_matching(pid, procs, ignored_roots):
            continue
        prev = prev_ticks.get(pid)
        if prev is None:
            continue
        delta_ticks = info.cpu_ticks - prev
        if delta_ticks <= 0:
            continue
        pct = 100.0 * (delta_ticks / clk_tck) / dt_seconds
        if pct >= cpu_pct_threshold:
            label = (info.cmdline.split()[0] if info.cmdline else "unknown").rsplit("/", 1)[-1]
            busy.append(f"pid={pid}({label} {pct:.0f}%)")
    return sorted(busy)


def parse_systemctl_show(output: str) -> dict[str, str]:
    props: dict[str, str] = {}
    for line in output.splitlines():
        if "=" in line:
            key, _, val = line.partition("=")
            props[key.strip()] = val.strip()
    return props


class SystemdRunnerProbe:
    """Live Linux / systemd probe feeding HostState into GateController."""

    def __init__(
        self,
        unit: str,
        *,
        kfd_root: Path = Path("/sys/class/kfd/kfd/proc"),
        proc_root: Path = Path("/proc"),
        cgroup_root: Path = Path("/sys/fs/cgroup"),
        interactive_idle_seconds: int = 600,
        cpu_pct_threshold: float = 25.0,
    ) -> None:
        self.unit = unit
        self.kfd_root = kfd_root
        self.proc_root = proc_root
        self.cgroup_root = cgroup_root
        self.interactive_idle_seconds = interactive_idle_seconds
        self.cpu_pct_threshold = cpu_pct_threshold
        self.clk_tck = int(os.sysconf(os.sysconf_names["SC_CLK_TCK"]))
        self.gate_pid = os.getpid()
        self._prev_ticks: dict[int, int] = {}
        self._prev_ts: float | None = None

    def _systemctl(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["systemctl", *args],
            capture_output=True,
            text=True,
            check=False,
            timeout=30,
        )

    def unit_active_and_cgroup(self) -> tuple[bool, str, bool]:
        # Omit --value: systemctl show does not guarantee CLI -p order.
        res = self._systemctl("show", "-p", "ActiveState", "-p", "ControlGroup", self.unit)
        if res.returncode != 0:
            return False, "", False
        props = parse_systemctl_show(res.stdout)
        active = props.get("ActiveState", "") in {"active", "activating"}
        control_group = props.get("ControlGroup", "")
        return active, control_group, True

    def sample(self, now: float) -> HostState:
        runner_active, control_group, show_ok = self.unit_active_and_cgroup()
        if show_ok and control_group:
            runner_pids, cgroup_ok = read_cgroup_pids(self.cgroup_root, control_group)
        else:
            runner_pids, cgroup_ok = set(), (show_ok and not runner_active)

        procs = scan_procs(self.proc_root)
        if cgroup_ok:
            worker_running = detect_worker_running(procs, runner_pids)
        else:
            worker_running = detect_any_worker_running(procs)
        kfd_busy = detect_kfd_busy(self.kfd_root, procs, runner_pids, self.proc_root)

        who_res = subprocess.run(
            ["who", "-u"], capture_output=True, text=True, check=False, timeout=10
        )
        interactive_busy = (
            parse_who_active_users(who_res.stdout, self.interactive_idle_seconds)
            if who_res.returncode == 0
            else []
        )

        dt = (now - self._prev_ts) if self._prev_ts is not None else 0.0
        cpu_busy = detect_cpu_busy(
            procs,
            self._prev_ticks,
            dt,
            self.clk_tck,
            runner_pids,
            self.gate_pid,
            self.cpu_pct_threshold,
        )
        self._prev_ticks = {pid: info.cpu_ticks for pid, info in procs.items()}
        self._prev_ts = now

        return HostState(
            runner_active=runner_active,
            worker_running=worker_running,
            kfd_busy=kfd_busy,
            interactive_busy=interactive_busy,
            cpu_busy=cpu_busy,
            cgroup_ok=cgroup_ok,
        )

    def apply(self, decision: GateDecision, *, dry_run: bool) -> bool:
        if decision.action == "noop":
            return True
        if decision.action == "stop":
            # Re-verify cgroup readability and worker absence right before stopping.
            active, control_group, show_ok = self.unit_active_and_cgroup()
            if not show_ok or not active:
                return False
            runner_pids, cgroup_ok = read_cgroup_pids(self.cgroup_root, control_group)
            procs = scan_procs(self.proc_root)
            if not cgroup_ok:
                print(
                    "[runner-gate] aborting stop: runner cgroup unreadable",
                    flush=True,
                )
                return False
            if detect_worker_running(procs, runner_pids):
                print(
                    "[runner-gate] aborting stop: Runner.Worker started just before stop",
                    flush=True,
                )
                return False
        if dry_run:
            print(f"[runner-gate] DRY-RUN systemctl {decision.action} {self.unit}", flush=True)
            return True
        res = self._systemctl(decision.action, self.unit)
        if res.returncode != 0:
            print(
                f"[runner-gate] systemctl {decision.action} {self.unit} failed "
                f"(rc={res.returncode}): {res.stderr.strip()}",
                file=sys.stderr,
                flush=True,
            )
            return False
        return True


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Pause a self-hosted ROCm GitHub Actions runner while the host is busy."
    )
    parser.add_argument("--unit", required=True, help="systemd unit name of the GitHub runner")
    parser.add_argument(
        "--quiet-seconds",
        type=_non_negative_float,
        default=120.0,
        help="seconds the host must remain free before resuming the runner (default: 120)",
    )
    parser.add_argument(
        "--poll-seconds",
        type=_non_negative_float,
        default=5.0,
        help="seconds between host occupancy checks (default: 5)",
    )
    parser.add_argument(
        "--interactive-idle-seconds",
        type=int,
        default=600,
        help="who -u idle threshold in seconds for active users (default: 600)",
    )
    parser.add_argument(
        "--cpu-pct",
        type=_non_negative_float,
        default=25.0,
        help="per-process CPU%% threshold for non-runner user processes (default: 25)",
    )
    parser.add_argument(
        "--cpu-debounce",
        type=_positive_int,
        default=2,
        help="consecutive CPU-busy polls required before pausing (default: 2, must be >= 1)",
    )
    parser.add_argument("--kfd-proc", type=Path, default=Path("/sys/class/kfd/kfd/proc"))
    parser.add_argument("--proc", type=Path, default=Path("/proc"))
    parser.add_argument("--cgroup-root", type=Path, default=Path("/sys/fs/cgroup"))
    parser.add_argument("--dry-run", action="store_true", help="log actions without calling systemctl")
    parser.add_argument("--once", action="store_true", help="run a single check and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    stop_requested = False

    def handle_signal(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    probe = SystemdRunnerProbe(
        args.unit,
        kfd_root=args.kfd_proc,
        proc_root=args.proc,
        cgroup_root=args.cgroup_root,
        interactive_idle_seconds=args.interactive_idle_seconds,
        cpu_pct_threshold=args.cpu_pct,
    )
    controller = GateController(
        GateConfig(
            quiet_seconds=args.quiet_seconds,
            interactive_idle_seconds=args.interactive_idle_seconds,
            cpu_pct_threshold=args.cpu_pct,
            cpu_debounce_polls=args.cpu_debounce,
        )
    )

    last_log_key = ""
    last_wait_log = -1e9
    while not stop_requested:
        now = time.monotonic()
        state = probe.sample(now)
        decision = controller.step(state, now)
        msg = f"[runner-gate] action={decision.action} {decision.reason}"
        is_wait = decision.action == "noop" and "quiet window" in decision.reason
        log_key = "waiting-quiet" if is_wait else msg
        if (
            decision.action != "noop"
            or log_key != last_log_key
            or (is_wait and now - last_wait_log >= 30.0)
        ):
            print(msg, flush=True)
            last_log_key = log_key
            if is_wait:
                last_wait_log = now
        probe.apply(decision, dry_run=args.dry_run)
        if args.once:
            break
        time.sleep(max(0.5, args.poll_seconds))
    return 0


if __name__ == "__main__":
    sys.exit(main())
