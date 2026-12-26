"""Tests for .github/ci/runner_gate.py."""

from __future__ import annotations

from pathlib import Path

import pytest
from runner_gate import (
    GateConfig,
    GateController,
    HostState,
    ProcInfo,
    build_parser,
    detect_cpu_busy,
    detect_kfd_busy,
    detect_worker_running,
    parse_systemctl_show,
    parse_who_active_users,
    read_cgroup_pids,
    scan_procs,
)


def _write_proc(
    proc: Path,
    pid: int,
    *,
    ppid: int = 1,
    uid: int = 1000,
    state: str = "S",
    utime: int = 10,
    stime: int = 5,
    cmdline: bytes = b"/usr/bin/python3\x00train.py\x00",
) -> None:
    pdir = proc / str(pid)
    pdir.mkdir(parents=True, exist_ok=True)
    # 52 fields after comm isn't required; stat needs at least up to stime (index 12 after state).
    (pdir / "stat").write_text(
        f"{pid} (fake) {state} {ppid} {pid} {pid} 0 0 0 0 0 0 0 {utime} {stime} 0 0\n"
    )
    (pdir / "status").write_text(f"Name:\tfake\nUid:\t{uid}\t{uid}\t{uid}\t{uid}\n")
    (pdir / "cmdline").write_bytes(cmdline)


def test_parse_who_active_users_matches_status_collector_rules() -> None:
    sample = "\n".join(
        [
            "berto    rex/2376     2026-12-22 19:54   ?          2376 (user@example.com)",
            "deano    pts/0        2026-12-26 10:00  old         3000 (100.64.0.2)",
            "howard   pts/1        2026-12-26 22:00 00:15        3001 (100.64.0.3)",
            "duster   pts/2        2026-12-26 22:10 00:05        3002 (100.64.0.4)",
            "carlo    pts/3        2026-12-26 22:15   .          3003 (100.64.0.5)",
        ]
    )
    assert parse_who_active_users(sample, max_idle_seconds=600) == ["carlo", "duster"]


def test_gate_stops_idle_runner_immediately_on_kfd_busy() -> None:
    ctrl = GateController(GateConfig(quiet_seconds=120.0))
    d = ctrl.step(
        HostState(
            runner_active=True,
            worker_running=False,
            kfd_busy=["pid=500(luce_server)"],
            interactive_busy=[],
            cpu_busy=[],
        ),
        now=10.0,
    )
    assert d.action == "stop"
    assert "kfd:" in d.reason


def test_gate_never_stops_while_runner_worker_is_active() -> None:
    ctrl = GateController(GateConfig(quiet_seconds=120.0))
    d1 = ctrl.step(
        HostState(
            runner_active=True,
            worker_running=True,
            kfd_busy=["pid=500(luce_server)"],
            interactive_busy=["berto"],
            cpu_busy=["pid=500(luce_server 90%)"],
        ),
        now=10.0,
    )
    assert d1.action == "noop"
    assert "waiting for active CI job" in d1.reason

    # The instant the CI job exits, the still-busy box pauses the runner.
    d2 = ctrl.step(
        HostState(
            runner_active=True,
            worker_running=False,
            kfd_busy=["pid=500(luce_server)"],
            interactive_busy=[],
            cpu_busy=[],
        ),
        now=15.0,
    )
    assert d2.action == "stop"


def test_gate_refuses_stop_when_cgroup_unreadable() -> None:
    ctrl = GateController(GateConfig(quiet_seconds=120.0))
    d = ctrl.step(
        HostState(
            runner_active=True,
            worker_running=False,
            kfd_busy=["pid=500(luce_server)"],
            interactive_busy=[],
            cpu_busy=[],
            cgroup_ok=False,
        ),
        now=10.0,
    )
    assert d.action == "noop"
    assert "cgroup unreadable" in d.reason


def test_gate_never_starts_while_worker_still_running_during_transition() -> None:
    ctrl = GateController(GateConfig(quiet_seconds=0.0))
    d = ctrl.step(
        HostState(
            runner_active=False,
            worker_running=True,
            kfd_busy=[],
            interactive_busy=[],
            cpu_busy=[],
        ),
        now=10.0,
    )
    assert d.action == "noop"
    assert "CI job still running" in d.reason


def test_gate_waits_for_quiet_window_before_resuming_and_resets_on_blip() -> None:
    ctrl = GateController(GateConfig(quiet_seconds=120.0))
    free = HostState(False, False, [], [], [])
    busy = HostState(False, False, ["pid=99(lorc_daemon)"], [], [])

    assert ctrl.step(busy, now=0.0).action == "noop"
    assert ctrl.step(free, now=10.0).action == "noop"
    assert ctrl.step(free, now=129.0).action == "noop"
    # Busy blip resets the quiet timer.
    assert ctrl.step(busy, now=129.5).action == "noop"
    assert ctrl.step(free, now=130.0).action == "noop"
    assert ctrl.step(free, now=249.0).action == "noop"
    resumed = ctrl.step(free, now=250.0)
    assert resumed.action == "start"


def test_gate_debounces_single_cpu_spike_and_handles_zero_debounce() -> None:
    ctrl = GateController(GateConfig(quiet_seconds=120.0, cpu_debounce_polls=2))
    cpu_spike = HostState(True, False, [], [], ["pid=777(python3 40%)"])
    free = HostState(True, False, [], [], [])

    # Single poll does not pause the runner.
    assert ctrl.step(cpu_spike, now=10.0).action == "noop"
    assert ctrl.step(free, now=15.0).action == "noop"
    # Two consecutive busy polls pause the runner.
    assert ctrl.step(cpu_spike, now=20.0).action == "noop"
    assert ctrl.step(cpu_spike, now=25.0).action == "stop"

    # Defensive: even if constructed programmatically with debounce=0, empty
    # cpu_busy must never trigger a stop.
    zero_ctrl = GateController(GateConfig(quiet_seconds=120.0, cpu_debounce_polls=0))
    assert zero_ctrl.step(free, now=10.0).action == "noop"


def test_cli_rejects_zero_cpu_debounce() -> None:
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["--unit", "runner.service", "--cpu-debounce", "0"])


def test_kfd_and_worker_detection_with_cgroup_isolation(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    kfd = tmp_path / "kfd"
    cg_root = tmp_path / "cgroup"
    unit_cg = cg_root / "system.slice" / "actions.runner.test.service"
    unit_cg.mkdir(parents=True)

    # Runner listener + worker + child GPU test inside runner cgroup.
    _write_proc(proc, 100, ppid=1, uid=1000, cmdline=b"/home/runner/Runner.Listener\x00run\x00")
    _write_proc(proc, 101, ppid=100, uid=1000, cmdline=b"/home/runner/Runner.Worker\x00spawn\x00")
    _write_proc(proc, 102, ppid=101, uid=1000, cmdline=b"/tmp/test_rocmfp4\x00")
    # rocm-smi monitor and zombie KFD entry outside runner cgroup.
    _write_proc(
        proc,
        200,
        ppid=1,
        uid=1000,
        cmdline=b"/usr/bin/python3\x00/opt/rocm/bin/rocm-smi\x00--showevents\x00",
    )
    _write_proc(proc, 201, ppid=1, uid=1000, state="Z", cmdline=b"old_server\x00")
    # Genuine external GPU job, even under the same uid=1000 (like lucebox3).
    _write_proc(proc, 300, ppid=1, uid=1000, cmdline=b"/home/berto/luce_server\x00--port\x008080\x00")

    unit_cg.joinpath("cgroup.procs").write_text("100\n101\n102\n")
    for pid in (102, 200, 201, 300, 999999):
        (kfd / str(pid)).mkdir(parents=True)

    runner_pids, ok = read_cgroup_pids(cg_root, "/system.slice/actions.runner.test.service")
    assert ok is True
    missing_pids, missing_ok = read_cgroup_pids(cg_root, "/system.slice/no-such.service")
    assert missing_pids == set()
    assert missing_ok is False

    procs = scan_procs(proc)
    assert detect_worker_running(procs, runner_pids) is True
    busy = detect_kfd_busy(kfd, procs, runner_pids, proc)
    assert busy == ["pid=300(luce_server)"]


def test_detect_cpu_busy_excludes_runner_and_telemetry_collector() -> None:
    procs = {
        100: ProcInfo(100, 1, 1000, "R", 500, "/home/gh-runner/actions-runner/Runner.Worker"),
        101: ProcInfo(101, 100, 1000, "R", 900, "clang++ -O2 kernel.hip"),
        200: ProcInfo(200, 1, 1000, "S", 10, "/bin/bash /home/lucebox6/push_lucebox_status.sh"),
        201: ProcInfo(201, 200, 1000, "R", 400, "python3 -c status"),
        300: ProcInfo(300, 1, 1001, "R", 400, "/usr/bin/python3 eval.py"),
        400: ProcInfo(400, 1, 0, "R", 400, "/usr/sbin/root_daemon"),
    }
    prev = {100: 100, 101: 100, 200: 10, 201: 100, 300: 100, 400: 100}

    busy = detect_cpu_busy(
        procs,
        prev,
        dt_seconds=5.0,
        clk_tck=100,
        runner_pids={100},
        gate_pid=999,
        cpu_pct_threshold=25.0,
    )
    assert busy == ["pid=300(python3 60%)"]


def test_parse_systemctl_show_is_order_independent() -> None:
    out = "ControlGroup=/system.slice/actions.runner.foo.service\nActiveState=active\n"
    parsed = parse_systemctl_show(out)
    assert parsed["ActiveState"] == "active"
    assert parsed["ControlGroup"] == "/system.slice/actions.runner.foo.service"
