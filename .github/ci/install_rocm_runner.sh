#!/usr/bin/env bash
# Safely install a self-hosted ROCm CI runner and/or its occupancy gate on a
# shared Lucebox (R9700 gfx1201 + Strix Halo gfx1151).
#
# Modes:
#   1) Full isolated runner + gate (e.g. lucebox6):
#        sudo bash .github/ci/install_rocm_runner.sh install-runner \
#          --repo https://github.com/Luce-Org/lucebox \
#          --token <REGISTRATION_TOKEN> \
#          [--name lucebox6] [--with-serve] [--tarball /path/to/runner.tar.gz]
#
#      Creates a dedicated unprivileged `gh-runner` account (locked password,
#      only `video,render` groups — no sudo, lxd, docker, SSH keys, or status
#      ingest tokens), verifies the pinned GitHub runner tarball SHA-256, adds
#      OOMPolicy=continue + Restart=always + Nice=10, and enables the occupancy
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

install_gate_unit() {
  local runner_unit=$1 quiet_seconds=$2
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

[Install]
WantedBy=multi-user.target
EOF
  chmod 0644 "$GATE_UNIT"
  systemctl daemon-reload
  systemctl enable --now lucebox-ci-gate.service
  echo "[ok] installed and started lucebox-ci-gate.service for ${runner_unit}"
}

check_rocm_host() {
  local with_serve=$1
  [[ "$(uname -m)" == "x86_64" ]] || die "expected x86_64 host"
  [[ -x /opt/rocm/bin/rocminfo ]] || die "/opt/rocm/bin/rocminfo missing"
  local info
  info="$(timeout 10 /opt/rocm/bin/rocminfo)" || die "rocminfo failed or hung"
  grep -qF "gfx1201" <<<"$info" || die "gfx1201 (R9700) not found in rocminfo"
  grep -qF "gfx1151" <<<"$info" || die "gfx1151 (Strix Halo) not found in rocminfo"

  local required=(
    "/opt/models/Qwen3.8-27B-UD-IQ4_XS.gguf"
    "/opt/models/DeepSeek-V4.1-Flash-1017-DSpark-draft-MXFP4-Q8.gguf"
  )
  if [[ "$with_serve" == "1" ]]; then
    required+=(
      "/opt/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
      "/opt/models/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf"
    )
  fi
  local m
  for m in "${required[@]}"; do
    [[ -r "$m" ]] || die "required model missing or unreadable: $m"
  done
}

cmd_install_runner() {
  local repo="" token="" name="" with_serve="0" tarball="" quiet_seconds="120"
  name="$(hostname -s)"
  while (( $# > 0 )); do
    case "$1" in
      --repo) repo=${2:?}; shift 2 ;;
      --token) token=${2:?}; shift 2 ;;
      --name) name=${2:?}; shift 2 ;;
      --with-serve) with_serve="1"; shift ;;
      --tarball) tarball=${2:?}; shift 2 ;;
      --quiet-seconds) quiet_seconds=${2:?}; shift 2 ;;
      *) die "unknown option: $1" ;;
    esac
  done
  [[ -n "$repo" ]] || die "--repo is required (e.g. https://github.com/Luce-Org/lucebox)"
  [[ -n "$token" ]] || die "--token is required"

  need_root
  check_rocm_host "$with_serve"

  # Create isolated unprivileged account with ONLY GPU access (video, render).
  if ! id "$RUNNER_USER" >/dev/null 2>&1; then
    useradd --create-home --shell /bin/bash --comment "GitHub Actions CI runner" "$RUNNER_USER"
    usermod -L "$RUNNER_USER"
  fi
  usermod -G video,render "$RUNNER_USER"
  chmod 0750 "/home/${RUNNER_USER}"

  # Verify the account cannot escalate through admin groups.
  local groups_out
  groups_out="$(id -nG "$RUNNER_USER")"
  for forbidden in sudo admin wheel lxd docker root; do
    if grep -qw "$forbidden" <<<"$groups_out"; then
      die "refusing to run public-repo CI as ${RUNNER_USER} with group ${forbidden}"
    fi
  done

  # Verify the isolated user can actually read the required models.
  runuser -u "$RUNNER_USER" -- test -r /opt/models/Qwen3.8-27B-UD-IQ4_XS.gguf \
    || die "${RUNNER_USER} cannot read /opt/models/Qwen3.8-27B-UD-IQ4_XS.gguf (check permissions)"
  runuser -u "$RUNNER_USER" -- test -r /opt/models/DeepSeek-V4.1-Flash-1017-DSpark-draft-MXFP4-Q8.gguf \
    || die "${RUNNER_USER} cannot read /opt/models/DeepSeek-V4.1-Flash-1017-DSpark-draft-MXFP4-Q8.gguf (check permissions)"
  if [[ "$with_serve" == "1" ]]; then
    runuser -u "$RUNNER_USER" -- test -r /opt/models/Qwen3.8-27B-DFlash2-Q8_0.gguf \
      || die "${RUNNER_USER} cannot read /opt/models/Qwen3.8-27B-DFlash2-Q8_0.gguf"
    runuser -u "$RUNNER_USER" -- test -r /opt/models/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf \
      || die "${RUNNER_USER} cannot read /opt/models/DeepSeek-V4.1-Flash-1017-ROCMFP2S-IM1017.gguf"
  fi

  local runner_dir="/home/${RUNNER_USER}/actions-runner"
  install -d -o "$RUNNER_USER" -g "$RUNNER_USER" -m 0750 "$runner_dir"

  if [[ ! -x "${runner_dir}/config.sh" ]]; then
    local archive
    if [[ -n "$tarball" ]]; then
      archive="$tarball"
    else
      archive="/tmp/${RUNNER_TARBALL}"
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

  # Register directly without passing the token through a shell command string.
  runuser -u "$RUNNER_USER" -- env -C "$runner_dir" ./config.sh \
    --unattended \
    --url "$repo" \
    --token "$token" \
    --name "$name" \
    --labels "$labels" \
    --work _work \
    --replace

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
  [[ -n "$runner_unit" ]] || die "svc.sh did not record a service name in .service"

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
EOF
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
  need_root
  systemctl cat "$runner_unit" >/dev/null 2>&1 || die "systemd unit not found: $runner_unit"
  install_gate_unit "$runner_unit" "$quiet_seconds"
}

case "${1:-}" in
  install-runner) shift; cmd_install_runner "$@" ;;
  install-gate) shift; cmd_install_gate "$@" ;;
  *)
    echo "usage: $0 install-runner --repo URL --token TOKEN [--name NAME] [--with-serve] [--tarball FILE] [--quiet-seconds N]" >&2
    echo "       $0 install-gate --unit RUNNER_SERVICE [--quiet-seconds N]" >&2
    exit 2
    ;;
esac
