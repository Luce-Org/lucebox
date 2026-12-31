#!/usr/bin/env bash
# Safely install a self-hosted ROCm CI runner and/or its occupancy gate on a
# shared Lucebox (R9700 gfx1201 + Strix Halo gfx1151).
#
# Modes:
#   1) Full isolated runner + gate (e.g. lucebox6):
#        gh api -X POST repos/Luce-Org/lucebox/actions/runners/registration-token --jq .token \
#          | sudo bash .github/ci/install_rocm_runner.sh install-runner \
#              --repo https://github.com/Luce-Org/lucebox \
#              --token-stdin [--name lucebox6] [--with-serve]
#
#      Creates a dedicated unprivileged `gh-runner` account (locked password,
#      nologin shell, no SSH authorized_keys, only `video,render` groups — no
#      sudo, lxd, docker, or status ingest tokens), verifies the pinned GitHub
#      runner tarball SHA-256 in a private mktemp dir, passes the registration
#      token via environment (ACTIONS_RUNNER_INPUT_TOKEN) rather than argv,
#      sandboxes the runner service with systemd directives (NoNewPrivileges,
#      RestrictSUIDSGID, ProtectSystem=full, PrivateTmp, UMask=0077,
#      OOMPolicy=continue, Restart=always, Nice=10), and enables the occupancy
#      gate so GitHub never routes jobs here while developers are using the box.
#
#   2) Gate only on an existing runner (e.g. lucebox3, without disrupting jobs):
#        sudo bash .github/ci/install_rocm_runner.sh install-gate \
#          --unit actions.runner.Luce-Org-lucebox-hub.lucebox3.service
set -euo pipefail

RUNNER_VERSION="2.339.1"
RUNNER_TARBALL="actions-runner-linux-x64-${RUNNER_VERSION}.tar.gz"
RUNNER_URL="https://github.com/actions/runner/releases/download/v${RUNNER_VERSION}/${RUNNER_TARBALL}"
RUNNER_SHA256="54f810059f43463d2caf9d57fec2fc04fab8f57fd207c6d77be57ff7f07ba11f"

RUNNER_USER="gh-runner"
GATE_BIN="/usr/local/sbin/lucebox-runner-gate"
GATE_UNIT="/etc/systemd/system/lucebox-ci-gate.service"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() { echo "error: $*" >&2; exit 1; }
need_root() { [[ "${EUID}" -eq 0 ]] || die "run as root (use sudo)"; }

validate_unit_name() {
  [[ "$1" =~ ^[A-Za-z0-9@._:-]+\.service$ ]] || die "invalid systemd unit name: $1"
}

validate_quiet_seconds() {
  [[ "$1" =~ ^[0-9]+$ ]] || die "quiet-seconds must be a non-negative integer: $1"
}

install_runner_memlock_dropin() {
  local runner_unit=$1
  validate_unit_name "$runner_unit"
  install -d -m 0755 "/etc/systemd/system/${runner_unit}.d"
  # Bound mlock to 112 GiB so DeepSeek V4.1 Flash's Strix Halo locked host tier
  # fits in RAM while leaving >= 12 GiB un-lockable for the kernel, SSH, and
  # memory guard on a 128 GB box rather than allowing an unbounded `infinity` lock.
  cat > "/etc/systemd/system/${runner_unit}.d/memlock.conf" <<'EOF'
[Service]
LimitMEMLOCK=112G
EOF
  chmod 0644 "/etc/systemd/system/${runner_unit}.d/memlock.conf"
}

install_gate_unit() {
  local runner_unit=$1 quiet_seconds=$2
  validate_unit_name "$runner_unit"
  validate_quiet_seconds "$quiet_seconds"
  [[ -f "${SCRIPT_DIR}/runner_gate.py" ]] || die "missing ${SCRIPT_DIR}/runner_gate.py"

  install -o root -g root -m 0755 "${SCRIPT_DIR}/runner_gate.py" "$GATE_BIN"
  cat > "$GATE_UNIT" <<EOF
[Unit]
Description=Lucebox CI runner occupancy gate (${runner_unit})
After=network-online.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 ${GATE_BIN} --unit ${runner_unit} --quiet-seconds ${quiet_seconds}
Restart=always
RestartSec=10
NoNewPrivileges=yes
ProtectHome=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
PrivateTmp=yes

[Install]
WantedBy=multi-user.target
EOF
  chmod 0644 "$GATE_UNIT"
  systemctl daemon-reload
  # Always restart after updating the binary/unit so re-runs do not leave an
  # older gate process active.
  systemctl enable lucebox-ci-gate.service
  systemctl restart lucebox-ci-gate.service
  echo "[ok] installed and started lucebox-ci-gate.service for ${runner_unit}"
}

required_models() {
  local with_serve=$1
  printf '%s\n' "/opt/models/DeepSeek-V4.1-Flash-1214-DSpark-draft-MXFP4-Q8.gguf"
  if [[ "$with_serve" == "1" ]]; then
    printf '%s\n' \
      "/opt/models/muse-glimmer-1.5-30b/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
      "/opt/models/muse-glimmer-1.5-30b/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" \
      "/opt/models/luceloop-26b-fast/LuceLoop-26B-Fast-IQ4_NL.gguf" \
      "/opt/models/luceloop-26b-fast/mtp.safetensors" \
      "/opt/models/luceqwen4-35b-fast/LuceQwen4-35B-Fast-IQ4_NL-00001-of-00002.gguf" \
      "/opt/models/luceqwen4-35b-fast/LuceQwen4-35B-Fast-IQ4_NL-00002-of-00002.gguf" \
      "/opt/models/nemochonk-nano-95b/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" \
      "/opt/models/nemochonk-nano-95b/MTP/mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf" \
      "/opt/models/DeepSeek-V4.1-Flash-1214-Fast-ROCMFP2S-MIX10-IM1214.gguf"
  fi
}

check_rocm_host() {
  local with_serve=$1
  [[ "$(uname -m)" == "x86_64" ]] || die "expected x86_64 host"
  [[ -x /opt/rocm/bin/rocminfo ]] || die "/opt/rocm/bin/rocminfo missing"
  local info
  info="$(timeout 10 /opt/rocm/bin/rocminfo)" || die "rocminfo failed or hung"
  grep -qF "gfx1201" <<<"$info" || die "gfx1201 (R9700) not found in rocminfo"
  grep -qF "gfx1151" <<<"$info" || die "gfx1151 (Strix Halo) not found in rocminfo"

  if [[ "$with_serve" == "1" ]]; then
    # Verify KFD GPU order and memory match the default serve profiles:
    # gfx1201 >= 30 GiB as hip:0, gfx1151 in [64, 160) GiB as hip:1
    # (>= 160 GiB selects ds41-r9700-gorgon instead of ds41-halo).
    python3 - <<'EOF' || die "KFD GPU order or memory does not match serve-smoke profiles (gfx1201>=30GiB, 64<=gfx1151<160GiB)"
import sys
from pathlib import Path

nodes = Path("/sys/class/kfd/kfd/topology/nodes")
if not nodes.is_dir():
    sys.exit(1)
gpus = []
for node in sorted(nodes.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 10**9):
    pf = node / "properties"
    if not pf.is_file():
        continue
    props = dict(line.split(" ", 1) for line in pf.read_text().splitlines() if " " in line)
    ver = int(props.get("gfx_target_version", "0"))
    if ver == 0:
        continue
    arch = f"gfx{ver // 10000}{(ver // 100) % 100:x}{ver % 100:x}"
    mem_bytes = 0
    mb = node / "mem_banks"
    if mb.is_dir():
        for bank in mb.iterdir():
            bp = bank / "properties"
            if bp.is_file():
                bprops = dict(line.split(" ", 1) for line in bp.read_text().splitlines() if " " in line)
                mem_bytes += int(bprops.get("size_in_bytes", "0"))
    gpus.append((arch, mem_bytes // (1024 ** 3)))

if (
    len(gpus) < 2
    or gpus[0][0] != "gfx1201"
    or gpus[0][1] < 30
    or gpus[1][0] != "gfx1151"
    or not (64 <= gpus[1][1] < 160)
):
    print(f"detected KFD GPUs: {gpus}", file=sys.stderr)
    sys.exit(1)
EOF
  fi

  local m
  while IFS= read -r m; do
    [[ -r "$m" ]] || die "required model missing or unreadable: $m"
  done < <(required_models "$with_serve")
}

cmd_install_runner() {
  local repo="" token="" token_file="" token_stdin="0" name="" with_serve="0" tarball="" quiet_seconds="120"
  name="$(hostname -s)"
  while (( $# > 0 )); do
    case "$1" in
      --repo) repo=${2:?}; shift 2 ;;
      --token) token=${2:?}; shift 2 ;;
      --token-file) token_file=${2:?}; shift 2 ;;
      --token-stdin) token_stdin="1"; shift ;;
      --name) name=${2:?}; shift 2 ;;
      --with-serve) with_serve="1"; shift ;;
      --tarball) tarball=${2:?}; shift 2 ;;
      --quiet-seconds) quiet_seconds=${2:?}; shift 2 ;;
      *) die "unknown option: $1" ;;
    esac
  done
  [[ -n "$repo" ]] || die "--repo is required (e.g. https://github.com/Luce-Org/lucebox)"
  [[ "$name" =~ ^[A-Za-z0-9._-]+$ ]] || die "invalid runner name: $name"
  validate_quiet_seconds "$quiet_seconds"

  if [[ "$token_stdin" == "1" ]]; then
    IFS= read -r token || true
  elif [[ -n "$token_file" ]]; then
    [[ -r "$token_file" ]] || die "token file unreadable: $token_file"
    IFS= read -r token < "$token_file" || true
  fi
  token="${token//$'\r'/}"
  [[ -n "$token" ]] || die "registration token required (use --token-stdin or --token-file)"

  need_root
  check_rocm_host "$with_serve"

  # Create or harden the isolated unprivileged account with ONLY GPU access
  # (video, render), locked password, nologin shell, and no SSH login keys.
  if ! id "$RUNNER_USER" >/dev/null 2>&1; then
    useradd --create-home --shell /usr/sbin/nologin --comment "GitHub Actions CI runner" "$RUNNER_USER"
  fi
  usermod -L -s /usr/sbin/nologin -G video,render "$RUNNER_USER"
  chmod 0750 "/home/${RUNNER_USER}"

  if [[ -s "/home/${RUNNER_USER}/.ssh/authorized_keys" ]]; then
    die "refusing to use pre-existing ${RUNNER_USER} account with SSH authorized_keys"
  fi
  local groups_out
  groups_out="$(id -nG "$RUNNER_USER")"
  for forbidden in sudo admin wheel lxd docker root; do
    if grep -qw "$forbidden" <<<"$groups_out"; then
      die "refusing to run public-repo CI as ${RUNNER_USER} with group ${forbidden}"
    fi
  done

  # Verify the isolated user can actually read the required models.
  local m
  while IFS= read -r m; do
    runuser -u "$RUNNER_USER" -- test -r "$m" \
      || die "${RUNNER_USER} cannot read ${m} (check permissions)"
  done < <(required_models "$with_serve")

  local runner_dir="/home/${RUNNER_USER}/actions-runner"
  install -d -o "$RUNNER_USER" -g "$RUNNER_USER" -m 0750 "$runner_dir"

  if [[ ! -x "${runner_dir}/config.sh" ]]; then
    local tmp_dir="" archive=""
    if [[ -n "$tarball" ]]; then
      [[ -f "$tarball" && ! -L "$tarball" ]] || die "tarball must be a regular file: $tarball"
      archive="$tarball"
    else
      tmp_dir="$(mktemp -d)"
      trap '[[ -n "${tmp_dir:-}" ]] && rm -rf "$tmp_dir"' RETURN
      archive="${tmp_dir}/${RUNNER_TARBALL}"
      curl -fsSL "$RUNNER_URL" -o "$archive"
    fi
    echo "${RUNNER_SHA256}  ${archive}" | sha256sum -c -
    tar -xzf "$archive" -C "$runner_dir"
    chown -R "${RUNNER_USER}:${RUNNER_USER}" "$runner_dir"
  fi

  local labels="gpu,strix-halo,gfx1151,rocm,hip,gfx1201,r9700,lucebox-rocm-ci,${name}"
  if [[ "$with_serve" == "1" ]]; then
    labels="${labels},lucebox-rocm-serve"
  fi

  # Pass the registration token via ACTIONS_RUNNER_INPUT_TOKEN in process
  # environment (0400 in /proc/<pid>/environ) rather than argv so local users
  # cannot observe it in any process's /proc/<pid>/cmdline.
  ACTIONS_RUNNER_INPUT_TOKEN="$token" \
    runuser -u "$RUNNER_USER" --whitelist-environment=ACTIONS_RUNNER_INPUT_TOKEN -- \
      env -C "$runner_dir" \
      ./config.sh \
      --unattended \
      --url "$repo" \
      --name "$name" \
      --labels "$labels" \
      --work _work \
      --replace
  unset token

  (
    cd "$runner_dir"
    if [[ -f .service ]]; then
      ./svc.sh stop || true
      ./svc.sh uninstall || true
    fi
    ./svc.sh install "$RUNNER_USER"
  )

  local runner_unit
  runner_unit="$(tr -d '\r\n' < "${runner_dir}/.service")"
  validate_unit_name "$runner_unit"

  install -d -m 0755 "/etc/systemd/system/${runner_unit}.d"
  cat > "/etc/systemd/system/${runner_unit}.d/restart.conf" <<'EOF'
[Service]
# An OOM-killed job must not take the CI runner down with it.
OOMPolicy=continue
# If the runner exits anyway (it exits 0 after an OOM kill), bring it back.
Restart=always
RestartSec=30
# Yield CPU scheduling to interactive developer workloads.
Nice=10
# Defense-in-depth sandboxing for public-repo CI (paired with
# approval_policy=all_external_contributors and isolated video,render-only UID).
NoNewPrivileges=yes
RestrictSUIDSGID=yes
ProtectSystem=full
ProtectKernelTunables=yes
ProtectKernelModules=yes
ProtectControlGroups=yes
PrivateTmp=yes
UMask=0077
EOF
  install_runner_memlock_dropin "$runner_unit"
  # Let lucebox-ci-gate.service own starting/stopping the runner so a reboot or
  # install never starts CI on top of an active developer workload.
  systemctl daemon-reload
  systemctl disable "$runner_unit" >/dev/null 2>&1 || true
  echo "[ok] installed ${runner_unit} as ${RUNNER_USER} (labels: ${labels}; managed by lucebox-ci-gate.service)"

  install_gate_unit "$runner_unit" "$quiet_seconds"
}

cmd_install_gate() {
  local runner_unit="" quiet_seconds="120"
  while (( $# > 0 )); do
    case "$1" in
      --unit) runner_unit=${2:?}; shift 2 ;;
      --quiet-seconds) quiet_seconds=${2:?}; shift 2 ;;
      *) die "unknown option: $1" ;;
    esac
  done
  [[ -n "$runner_unit" ]] || die "--unit is required"
  validate_unit_name "$runner_unit"
  validate_quiet_seconds "$quiet_seconds"
  need_root
  systemctl cat "$runner_unit" >/dev/null 2>&1 || die "systemd unit not found: $runner_unit"
  install_runner_memlock_dropin "$runner_unit"
  # Remove the runner's own boot auto-start symlink without stopping a running
  # job, so after a reboot lucebox-ci-gate.service controls when it starts.
  systemctl disable "$runner_unit" >/dev/null 2>&1 || true
  install_gate_unit "$runner_unit" "$quiet_seconds"
}

case "${1:-}" in
  install-runner) shift; cmd_install_runner "$@" ;;
  install-gate) shift; cmd_install_gate "$@" ;;
  *)
    echo "usage: $0 install-runner --repo URL (--token-stdin | --token-file FILE | --token TOKEN) [--name NAME] [--with-serve] [--tarball FILE] [--quiet-seconds N]" >&2
    echo "       $0 install-gate --unit RUNNER_SERVICE [--quiet-seconds N]" >&2
    exit 2
    ;;
esac
