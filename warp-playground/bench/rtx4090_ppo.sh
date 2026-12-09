#!/bin/bash
# PPO timing runs of the report on a second machine: Warp (parity and lean) and RSL-RL, Cartpole, pick cube, G1 scaling.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
PG=$ROOT/mujoco_playground
PY=$PG/.venv/bin/python
OUT=$ROOT/warp-playground/results/rtx4090
mkdir -p $OUT
export G1_TRAJECTORY=${G1_TRAJECTORY:-$(dirname $ROOT)/data/lafan1_g1/dance1_subject2.npz}  # LAFAN1 clip, see mujoco_playground/VENDORED.md
cd $PG

if [ ! -f $G1_TRAJECTORY ]; then
  $PY -m mujoco_playground.tasks.whole_body.tracking.csv_to_npz \
      --input_csv=${G1_TRAJECTORY%.npz}.csv --output_npz=$G1_TRAJECTORY > $OUT/csv_to_npz.log 2>&1
fi
[ -f $ROOT/warp-playground/assets/so101_pick_cube.mjb ] || PYTHONPATH=$ROOT/warp-playground $PY $ROOT/warp-playground/bench/introspect_pick.py > $OUT/introspect_pick.log 2>&1
[ -f $ROOT/warp-playground/assets/g1_tracking.mjb ] || PYTHONPATH=$ROOT/warp-playground $PY $ROOT/warp-playground/bench/introspect_g1.py $G1_TRAJECTORY > $OUT/introspect_g1.log 2>&1

warp() {  # name, args...
  local name=$1; shift
  [ -f $OUT/$name.json ] && return
  PYTHONPATH=${WARP_PATH:+$WARP_PATH:}$ROOT/warp-nn:$ROOT/warp-playground $PY -m wpg.train "$@" --json $OUT/$name.json > $OUT/$name.log 2>&1
  echo "$name: $(grep -o '"iteration_ms": [0-9.]*' $OUT/$name.json)"
}
torch_run() {  # name, env, overrides, [env overrides]
  local name=$1 env=$2 over=$3 envover=${4:-}
  [ -f $OUT/$name.json ] && return
  local extra=()
  [ -n "$envover" ] && extra=(--env_overrides "$envover")
  $PY -m mujoco_playground.rl.rsl_rl.train --env $env --overrides "$over" "${extra[@]}" --logdir $OUT/logs_$name > $OUT/$name.log 2>&1
  $PY $ROOT/warp-playground/bench/parse_rsl_log.py $OUT/$name.log $OUT/$name.json
}

G1ENV="{\"trajectory_path\": \"$G1_TRAJECTORY\"}"
warp warp_cartpole_parity --env CartpoleBalance --iterations 40
warp warp_cartpole_lean --env CartpoleBalance --iterations 40 --reset_forward kinematics --pdl
torch_run torch_cartpole CartpoleBalance '{"max_iterations": 40}'
warp warp_pick_parity --env SO101PickCube --iterations 30
warp warp_pick_lean --env SO101PickCube --iterations 30 --reset_forward kinematics --pdl
torch_run torch_pick SO101PickCube '{"max_iterations": 30}'
for n in 1024 2048 4096; do
  warp warp_g1_n${n}_parity --env G1WholeBodyTracking --num_envs $n --iterations 20
  warp warp_g1_n${n}_lean --env G1WholeBodyTracking --num_envs $n --iterations 20 --reset_forward kinematics --pdl
  torch_run torch_g1_n$n G1WholeBodyTracking "{\"max_iterations\": 15, \"nworld\": $n}" "$G1ENV"
done
echo PPO_DONE
