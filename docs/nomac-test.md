# NoMac test plan: `fastwan check --backend metal`

Hardware gate for the native Metal backend (`docs/metal.md`): run
`fastwan check --backend metal` on a real Apple Silicon Mac. The route is
**NoMac** (on-demand cloud Macs for agents, nomac.app) — $0.90/hr billed
per minute, prepaid credit, M4–M6, Xcode preinstalled, access over MCP.

## Preconditions (already true)

- NoMac is connected: connector `custom.nomac`, helper
  `~/workspace/custom-connectors/custom.nomac/bin/client.py`, doc at
  `~/workspace/custom-connectors/custom.nomac/CONNECTOR.md`.
- Credit verified 2026-12-07: **$10.00 spendable = 11.1 hours**, $0.90/hr,
  no Mac running, auto top-up OFF.
- Branch `metal-target` pushed to `zaitrarrio/fastwan-rs` (this plan runs
  against that branch's tip).

## Cost and limits

- A check-only session is expected to take **15–30 minutes** of Mac time
  (clone + release build of the workspace + the check run): **~$0.25–$0.45**.
- `start_mac` defaults: 2 h max, $5 spend cap, 10 min idle timeout. Set
  the spend cap explicitly and stop the Mac as soon as the check output is
  captured. One Mac at a time on this account.
- **Do not start a billable Mac without the user confirming the spend.**

## Script (run from this VM, in order)

```bash
# 1. Prove the connection and the credit (free read, no Mac started).
echo '{}' > /tmp/nomac-credits-args.json
python3 ~/workspace/custom-connectors/custom.nomac/bin/client.py call-tool \
  --name get_mac_credits --arguments-file /tmp/nomac-credits-args.json
# expect: spendable $10.00 / 39960 s, $0.90/hr, no Mac running

# 2. Start a Mac (BILLABLE — only after the user confirms the spend).
#    limits: 30 min max, $2 spend cap, 10 min idle timeout.
cat > /tmp/nomac-start-args.json <<'EOF'
{
  "limits": {
    "max_duration_seconds": 1800,
    "spend_cap_microunits": 2000000,
    "idle_timeout_seconds": 600
  },
  "request_key": "fastwan-metal-check-1"
}
EOF
python3 ~/workspace/custom-connectors/custom.nomac/bin/client.py call-tool \
  --name start_mac --arguments-file /tmp/nomac-start-args.json
# record the returned session_id

# 3. On the Mac: clone the branch and build.
#    (Run each block with exec_mac, session_id from step 2; wait on long
#    jobs with get_mac_job rather than re-running them.)
#    a. Check the toolchain:
#       rustc --version && cargo --version || curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
#       (NoMac Macs ship Xcode; Rust is installed only if present — install
#       via rustup if the check above fails, then `source $HOME/.cargo/env`.)
#    b. Clone and build:
#       git clone --depth 1 --branch metal-target https://github.com/zaitrarrio/fastwan-rs.git fastwan-metal
#       cd fastwan-metal && cargo build --release --features metal
#    c. Run the gate (capture the FULL output):
#       ./target/release/fastwan check --backend metal
#    d. Sanity: confirm the device the check ran on:
#       ./target/release/fastwan check --backend metal 2>&1 | head -5
#       system_profiler SPHardwareDataType | grep -E "Chip|Model Name"
```

## What to capture and report

- The **full** `check --backend metal` output (pass/fail per op, not a
  summary): paste it verbatim into the report.
- Mac model + chip (`system_profiler` output above).
- Session duration and cost (from `get_mac_credits` before/after, or the
  session record).
- If any op fails: the op name, the shape, and the Metal vs CPU values
  from the check output — that is the bug report for the next fix pass.

## Scope limits for this run

- **Check only.** No weights are on the Mac and downloading the ~28 GB
  FastWan weights is out of scope. Do not run `generate` / `bench` /
  `serve` unless the check passes and the user approves.
- Stop the Mac promptly after capturing the output:
  `stop_mac` with the session_id. The Mac is deleted on stop except for
  `~/drive` — the check output lives in the `exec_mac` responses, so
  nothing needs downloading first.

## If it fails

- `insufficient_credit` from `start_mac`: buy credit first
  (`get_mac_checkout` returns a link the user pays in their browser;
  $10 packs, never expires), then retry with the same `request_key`.
- A build failure on the Mac is a real result: capture the full compiler
  output (MSL compile errors surface at runtime, as `InitError` /
  pipeline errors from `check`), stop the Mac, and report it.
- If the Mac has no Metal device (`MTLDevice::system_default()` returns
  none), `check` fails with a clear error — report that finding rather
  than working around it.
