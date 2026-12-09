#!/bin/bash
# Reruns after the first PPO pass: the PyTorch baselines with the CUDA 13 NVRTC builtins on the library path, the
# pick-cube runs with the committed model info, and Cartpole with PDL toggled separately from the lean reset.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PG=$ROOT/mujoco_playground
PY=$PG/.venv/bin/python
OUT=$ROOT/warp-playground/results/rtx4090
NV=$PG/.venv/lib/python3.12/site-packages/nvidia/cu13/lib
export G1_TRAJECTORY=${G1_TRAJECTORY:-$(dirname $ROOT)/data/lafan1_g1/dance1_subject2.npz}
cd $PG

for f in $OUT/torch_*.json; do  # parses of failed baseline runs hold no iterations
  python3 -c "import json,sys; sys.exit(0 if json.load(open('$f')) else 1)" || rm -f "$f"
done

warp() {
  local name=$1; shift
  [ -f $OUT/$name.json ] && return
  PYTHONPATH=${WARP_PATH:+$WARP_PATH:}$ROOT/warp-nn:$ROOT/warp-playground $PY -m wpg.train "$@" --json $OUT/$name.json > $OUT/$name.log 2>&1
  echo "$name: $(grep -o '"iteration_ms": [0-9.]*' $OUT/$name.json)"
}
torch_run() {
  local name=$1 env=$2 over=$3 envover=${4:-}
  [ -f $OUT/$name.json ] && return
  local extra=()
  [ -n "$envover" ] && extra=(--env_overrides "$envover")
  LD_LIBRARY_PATH=$NV:${LD_LIBRARY_PATH:-} $PY -m mujoco_playground.rl.rsl_rl.train --env $env --overrides "$over" "${extra[@]}" --logdir $OUT/logs_$name > $OUT/$name.log 2>&1
  $PY $ROOT/warp-playground/bench/parse_rsl_log.py $OUT/$name.log $OUT/$name.json
}

G1ENV="{\"trajectory_path\": \"$G1_TRAJECTORY\"}"
warp warp_cartpole_parity_pdl --env CartpoleBalance --iterations 40 --pdl
warp warp_cartpole_kinematics --env CartpoleBalance --iterations 40 --reset_forward kinematics
torch_run torch_cartpole CartpoleBalance '{"max_iterations": 40}'
warp warp_pick_parity --env SO101PickCube --iterations 30
warp warp_pick_lean --env SO101PickCube --iterations 30 --reset_forward kinematics --pdl
warp warp_pick_kinematics --env SO101PickCube --iterations 30 --reset_forward kinematics
torch_run torch_pick SO101PickCube '{"max_iterations": 30}'
for n in 1024 2048 4096; do
  warp warp_g1_n${n}_kinematics --env G1WholeBodyTracking --num_envs $n --iterations 20 --reset_forward kinematics
  torch_run torch_g1_n$n G1WholeBodyTracking "{\"max_iterations\": 15, \"nworld\": $n}" "$G1ENV"
done
echo PPO_REST_DONE
