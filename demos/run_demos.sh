#!/usr/bin/env bash
#
# Smoke run of every demo and application (issue #86): one converged increment per time step (demos/smoke.py), to
# check in minutes that a change did not break a demo. Entry point: `make demos` (light demos) or `make demos-all`.
#
# The tracked and new (not ignored) files of demos/ are copied to $SMOKE_DIR/demos and run there: your outputs are
# never touched, and the result folders of a run are not copied. One log per entry in $SMOKE_DIR/logs/.
#
# Usage: demos/run_demos.sh [--all] [--only REGEX] [--np N] [--timeout SECONDS] [--list]
#   --all        also run the entries marked heavy (out of memory on a laptop: run them on asimov)
#   --only REGEX run the entries whose name matches REGEX (grep -E), and the entries they need
#   --np N       MPI ranks of the entries marked mpi (default 1: python3, no mpirun)
#   --timeout S  per-entry time limit in seconds (default 1800)
#   --list       print the entries and exit
# Environment: SMOKE_DIR (default build/demos_smoke), DEMOS_PYTHON (python3), DEMOS_MPIRUN (mpirun).
# Exit code: 0 if no entry failed (skipped entries are not failures), 1 otherwise.

set -uo pipefail

# --- Entries --------------------------------------------------------------------------------------------------------
# name | folder run from (in demos/) | command | flags (comma separated)
# command: `script [arguments]` runs in smoke mode (demos/smoke.py: one increment per step); `-c <code>` (a
#          post-processing call of a batch, Python strings in single quotes) and `-m <module> [arguments]` (e.g. a
#          demo's own pytest folder) run as `python3 -c` / `python3 -m`, unchanged.
# flags: heavy (needs --all), mpi (runs on --np ranks; only the demos already run with mpirun, post-processing
#        included: the others and every post-processing stay serial), after=<name> (skipped unless <name> passed),
#        max=<N> (stop after N time integrations: optimisation loops)
ENTRIES=(
	"terzaghi/single_step | analytical_consolidation_1D/single_step | main.py | "
	"terzaghi/initialising_step | analytical_consolidation_1D/initialising_step | main.py | "
	"terzaghi/nondim_parameters | analytical_consolidation_1D/nondim_parameters | main.py | "
	"terzaghi/nondim_operator | analytical_consolidation_1D/nondim_operator | main.py | "
	"terzaghi/identification | analytical_consolidation_1D/terzaghi_identification | main.py --max-evaluations 3 --no-final-run | "
	"terzaghi/identification/tests | analytical_consolidation_1D/terzaghi_identification | -m pytest -q -p no:cacheprovider test | "
	"thermic/single_step | transient_thermic/single_step | main.py | "
	"thermic/initialising_step | transient_thermic/initialising_step | main.py | "
	"cube_hgo | cube_hgo | main.py | "
	"beam_flexion | beam_flexion | main.py | "
	"cylinder_bending_identification | cylinder_bending_identification | main.py --np 2 --max-evaluations 3 --no-final-run | "
	"smc/cell_continuity | smooth_muscle_cells/cell_continuity_equation | playground_cell_continuity.py | "
	"smc/rectangle_iso_contracted | smooth_muscle_cells/monophasic_environment/rectangle_iso_contracted | main.py | "
	"smc/rectangle_iso_fixed_sides | smooth_muscle_cells/monophasic_environment/rectangle_iso_contracted | main_fixed_sides.py | "
	"smc/cube_iso_contraction | smooth_muscle_cells/porous_hydrogel/cube_iso_contraction | main_internal_variable.py | "
	"smc/hill_box | smooth_muscle_cells/porous_hydrogel/hill_box | hill_box_uniaxial.py | mpi"
	"smc/hill_box/post_processing | smooth_muscle_cells/porous_hydrogel/hill_box | post_processing.py | after=smc/hill_box"
	"smc/hill_box/tests | smooth_muscle_cells/porous_hydrogel/hill_box | -m pytest -q -p no:cacheprovider test | "
	"smc/hill_cylinder_free | smooth_muscle_cells/porous_hydrogel/hill_cylinder_free | hill_cylinder_free.py | mpi"
	"smc/hill_cylinder_free/post_processing | smooth_muscle_cells/porous_hydrogel/hill_cylinder_free | cylinder_post_processing.py | after=smc/hill_cylinder_free"
	"app/gradient | applications/gradient | transverse_gradient.py | "
	"app/push_cornea/svk_constant | applications/push_cornea | svk_constant/main.py svk_constant/outputs | max=1"
	"app/push_cornea/svk_linear | applications/push_cornea | svk_linear/main.py svk_linear/outputs | max=1"
	"app/push_cornea/svk_exponential | applications/push_cornea | svk_exponential/main.py svk_exponential/outputs | max=1"
	"app/push_cornea/hgo_constant | applications/push_cornea | hgo_constant/main.py hgo_constant/outputs | max=1"
	"app/push_cornea/hgo_linear | applications/push_cornea | hgo_linear/main.py hgo_linear/outputs | max=1"
	"app/push_cornea/hgo_exponential | applications/push_cornea | hgo_exponential/main.py hgo_exponential/outputs | max=1"
	"app/jellyfish | applications/cylinder_jellyfish_contraction | main.py | heavy"
	"app/jellyfish/internal_variable | applications/cylinder_jellyfish_contraction | main_internal_variable.py | heavy,mpi"
	"app/jellyfish/internal_variable/post_processing | applications/cylinder_jellyfish_contraction | -c from main_internal_variable import plot_jellyfish_qois; plot_jellyfish_qois(qoi_file_path='outputs_int_var/results/jellyfish_contraction-qois.dat', radius=0.003, images_dir='outputs_int_var/images', stem_name='jellyfish_contraction') | heavy,after=app/jellyfish/internal_variable"
	"app/jellyfish/smooth_bcs | applications/cylinder_jellyfish_contraction | main_internal_variable_smooth_bcs.py | heavy"
	"app/hydrogel_inflation/reduced | applications/hydrogel_inflation | main_reduced_mesh.py | heavy,mpi"
	"app/hydrogel_inflation/reduced/post_processing | applications/hydrogel_inflation | -c from post_process import plot_3aiii_dynamics, plot_3d_xz_angled_evolution; from pathlib import Path; plot_3aiii_dynamics(dat_file='outputs/results/hydrogel_inflation-qois.dat', output_folder=Path('outputs/images')); plot_3d_xz_angled_evolution(dat_file='outputs/results/hydrogel_inflation-qois.dat', length=0.00025, radius=6e-05, y_c=0.0005, z_c=0.0004, output_folder=Path('outputs/images')) | heavy,after=app/hydrogel_inflation/reduced"
	# full mesh: same model as the reduced one, too costly for a smoke run (kept for reference)
	# "app/hydrogel_inflation/full | applications/hydrogel_inflation | main_full_mesh.py | heavy,mpi"
	# "app/hydrogel_inflation/full/post_processing | applications/hydrogel_inflation | -c from post_process import plot_3aiii_dynamics, plot_3d_xz_angled_evolution; from pathlib import Path; plot_3aiii_dynamics(dat_file='outputs/results/hydrogel_inflation-qois.dat', output_folder=Path('outputs/images')); plot_3d_xz_angled_evolution(dat_file='outputs/results/hydrogel_inflation-qois.dat', length=0.015, radius=6e-05, y_c=0.001, z_c=0.0004, output_folder=Path('outputs/images')) | heavy,after=app/hydrogel_inflation/full"
	"app/pillars/stage_a | applications/hill_microtissue_pillars | pillars_biaxial.py | heavy,mpi"
	"app/pillars/cut | applications/hill_microtissue_pillars | pillars_cut_to_core.py | heavy,after=app/pillars/stage_a"
	"app/pillars/stage_b | applications/hill_microtissue_pillars | pillars_uniaxial_release.py | heavy,mpi,after=app/pillars/cut"
	"app/pillars/post_processing_a | applications/hill_microtissue_pillars | pillars_post_processing.py --stage a | heavy,after=app/pillars/stage_a"
	"app/pillars/post_processing_b | applications/hill_microtissue_pillars | pillars_post_processing.py --stage b | heavy,after=app/pillars/stage_b"
	"app/pillars/post_processing_a_gel | applications/hill_microtissue_pillars | pillars_post_processing.py --stage a --whole-domain | heavy,after=app/pillars/stage_a"
	"app/pillars/post_processing_b_gel | applications/hill_microtissue_pillars | pillars_post_processing.py --stage b --whole-domain | heavy,after=app/pillars/stage_b"
	# Mostert et al. 2026 comparison: one case of the f_max sweep (100 kPa) per constraint, run as launch_sweep.sh runs
	# it (sweep_*.py in a case folder outputs_sweep/<geometry>/fmax_100kPa/ holding case.json, defaults of launch_sweep.sh)
	"app/mostert/cases | applications/mostert2026_constraints | -c import json, pathlib; base = {'f_max': 1e5, 'lmbda_opt': 1.0, 'width_fl': 0.15, 'k_e': 1e6, 'k_p': 1e6, 'pee_variant': 'tension_only', 'k_2p': 0.0}; extra = {'pillars': {'release_duration': 5.0}, 'cylinder_free': {'held': False}, 'cylinder_held': {'held': True}}; [pathlib.Path('outputs_sweep', g, 'fmax_100kPa').mkdir(parents=True, exist_ok=True) or pathlib.Path('outputs_sweep', g, 'fmax_100kPa', 'case.json').write_text(json.dumps(dict(geometry=g, **base, **e), indent=2)) for g, e in extra.items()] | heavy"
	"app/mostert/pillars/stage_a | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../pillars/sweep_pillars.py stage_a | heavy,mpi,after=app/mostert/cases"
	"app/mostert/pillars/cut | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../pillars/sweep_pillars.py cut | heavy,after=app/mostert/pillars/stage_a"
	"app/mostert/pillars/stage_b | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../pillars/sweep_pillars.py stage_b | heavy,mpi,after=app/mostert/pillars/cut"
	"app/mostert/pillars/post_processing_a | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../pillars/pillars_post_processing.py --stage a | heavy,after=app/mostert/pillars/stage_a"
	"app/mostert/pillars/post_processing_a_gel | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../pillars/pillars_post_processing.py --stage a --whole-domain | heavy,after=app/mostert/pillars/stage_a"
	"app/mostert/pillars/post_processing_b | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../pillars/pillars_post_processing.py --stage b | heavy,after=app/mostert/pillars/stage_b"
	"app/mostert/pillars/post_processing_b_gel | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../pillars/pillars_post_processing.py --stage b --whole-domain | heavy,after=app/mostert/pillars/stage_b"
	"app/mostert/pillars/cell_law | applications/mostert2026_constraints/outputs_sweep/pillars/fmax_100kPa | ../../../cell_law_plot.py | heavy,after=app/mostert/pillars/post_processing_a"
	"app/mostert/cylinder_free | applications/mostert2026_constraints/outputs_sweep/cylinder_free/fmax_100kPa | ../../../cylinder/sweep_cylinder.py | heavy,mpi,after=app/mostert/cases"
	"app/mostert/cylinder_free/post_processing | applications/mostert2026_constraints/outputs_sweep/cylinder_free/fmax_100kPa | ../../../cylinder/cylinder_post_processing.py | heavy,after=app/mostert/cylinder_free"
	"app/mostert/cylinder_free/cell_law | applications/mostert2026_constraints/outputs_sweep/cylinder_free/fmax_100kPa | ../../../cell_law_plot.py | heavy,after=app/mostert/cylinder_free/post_processing"
	"app/mostert/cylinder_held | applications/mostert2026_constraints/outputs_sweep/cylinder_held/fmax_100kPa | ../../../cylinder/sweep_cylinder.py | heavy,mpi,after=app/mostert/cases"
	"app/mostert/cylinder_held/post_processing | applications/mostert2026_constraints/outputs_sweep/cylinder_held/fmax_100kPa | ../../../cylinder/cylinder_post_processing.py | heavy,after=app/mostert/cylinder_held"
	"app/mostert/cylinder_held/cell_law | applications/mostert2026_constraints/outputs_sweep/cylinder_held/fmax_100kPa | ../../../cell_law_plot.py | heavy,after=app/mostert/cylinder_held/post_processing"
	"app/mostert/collect_sweep | applications/mostert2026_constraints | collect_sweep.py | heavy,after=app/mostert/cases"
)

# --- Options ---------------------------------------------------------------------------------------------------------
ALL=0
ONLY=""
NP=1
TIMEOUT=1800
LIST=0
while [ $# -gt 0 ]; do
	case "$1" in
		--all) ALL=1 ;;
		--only) ONLY="$2"; shift ;;
		--np) NP="$2"; shift ;;
		--timeout) TIMEOUT="$2"; shift ;;
		--list) LIST=1 ;;
		-h | --help) sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
		*) echo "Unknown option $1 (see --help)." >&2; exit 2 ;;
	esac
	shift
done

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SMOKE_DIR="${SMOKE_DIR:-$ROOT/build/demos_smoke}"
PYTHON="${DEMOS_PYTHON:-python3}"
MPIRUN="${DEMOS_MPIRUN:-mpirun}"
LOG_DIR="$SMOKE_DIR/logs"
export MPLBACKEND=Agg  # no figure window (a GUI backend can block a run without display)

hms() { printf "%d:%02d:%02d" $(($1 / 3600)) $(($1 % 3600 / 60)) $(($1 % 60)); }
trim() { local s="$1"; s="${s#"${s%%[![:space:]]*}"}"; echo "${s%"${s##*[![:space:]]}"}"; }
has_flag() { [[ ",$1," == *",$2,"* ]]; }
flag_value() { local f; IFS=',' read -ra f <<< "$1"; for x in "${f[@]}"; do [[ "$x" == "$2="* ]] && echo "${x#*=}"; done; }

NAMES=(); FOLDERS=(); COMMANDS=(); FLAGS=()
for entry in "${ENTRIES[@]}"; do
	IFS='|' read -r name folder command flags <<< "$entry"
	NAMES+=("$(trim "$name")"); FOLDERS+=("$(trim "$folder")"); COMMANDS+=("$(trim "$command")")
	FLAGS+=("$(trim "${flags// /}")")
done
N=${#NAMES[@]}

# --only: selected entries plus the chain they need (after=...).
declare -A SELECTED=()
for ((i = 0; i < N; i++)); do
	if [ -z "$ONLY" ] || echo "${NAMES[$i]}" | grep -Eq -- "$ONLY"; then SELECTED["${NAMES[$i]}"]=1; fi
done
for ((i = N - 1; i >= 0; i--)); do
	need="$(flag_value "${FLAGS[$i]}" after)"
	if [ -n "${SELECTED[${NAMES[$i]}]:-}" ] && [ -n "$need" ]; then SELECTED["$need"]=1; fi
done
for ((i = N - 1; i >= 0; i--)); do  # second pass: chains of length > 2 (stage B -> cut -> stage A)
	need="$(flag_value "${FLAGS[$i]}" after)"
	if [ -n "${SELECTED[${NAMES[$i]}]:-}" ] && [ -n "$need" ]; then SELECTED["$need"]=1; fi
done

if [ "$LIST" -eq 1 ]; then
	for ((i = 0; i < N; i++)); do
		[ -n "${SELECTED[${NAMES[$i]}]:-}" ] && printf "%-40s %-70s %s\n" "${NAMES[$i]}" "${FOLDERS[$i]}/${COMMANDS[$i]}" "${FLAGS[$i]}"
	done
	exit 0
fi

# --- Copy of demos/ (tracked + new files, not the ignored outputs) -----------------------------------------------------
rm -rf "$SMOKE_DIR/demos" "$LOG_DIR"
mkdir -p "$SMOKE_DIR" "$LOG_DIR"
if git -C "$ROOT" rev-parse --is-inside-work-tree > /dev/null 2>&1; then
	(cd "$ROOT" && git ls-files --cached --others --exclude-standard -z -- demos \
		| xargs -0 -I{} sh -c '[ -f "{}" ] && printf "%s\0" "{}"' \
		| tar --null -T - -cf -) | tar -C "$SMOKE_DIR" -xf -
else
	(cd "$ROOT" && find demos \( -type d \( -name '__pycache__' -o -name '*[Oo]utput*' -o -name '*[Rr]esult*' -o -name 'logs' \) \
		-prune \) -o -type f -print0 | tar --null -T - -cf -) | tar -C "$SMOKE_DIR" -xf -
fi

# --- Run -------------------------------------------------------------------------------------------------------------
declare -A STATUS=()
n_run=0; n_ok=0; n_fail=0; n_skip=0
FAILED=()
TOTAL=0
for ((i = 0; i < N; i++)); do [ -n "${SELECTED[${NAMES[$i]}]:-}" ] && TOTAL=$((TOTAL + 1)); done
echo "Smoke run of $TOTAL demo entries in $SMOKE_DIR (one increment per step; logs in $LOG_DIR)."
k=0
start_all=$SECONDS
for ((i = 0; i < N; i++)); do
	name="${NAMES[$i]}"; flags="${FLAGS[$i]}"
	[ -z "${SELECTED[$name]:-}" ] && continue
	k=$((k + 1))
	printf "[%2d/%d] %-50s " "$k" "$TOTAL" "$name"

	need="$(flag_value "$flags" after)"
	if has_flag "$flags" heavy && [ "$ALL" -eq 0 ]; then
		STATUS["$name"]=SKIP; n_skip=$((n_skip + 1)); echo "SKIP  heavy (--all)"; continue
	fi
	if [ -n "$need" ] && [ "${STATUS[$need]:-}" != OK ]; then
		STATUS["$name"]=SKIP; n_skip=$((n_skip + 1)); echo "SKIP  needs $need"; continue
	fi

	launcher=()
	if has_flag "$flags" mpi && [ "$NP" -gt 1 ]; then launcher=("$MPIRUN" -np "$NP"); fi
	smoke_args=()
	max="$(flag_value "$flags" max)"
	[ -n "$max" ] && smoke_args=(--max-integrations "$max")
	log="$LOG_DIR/${name//\//__}.log"

	cmd="${COMMANDS[$i]}"
	if [[ "$cmd" == "-c "* ]]; then
		run=("$PYTHON" -c "${cmd#-c }")
	elif [[ "$cmd" == "-m "* ]]; then
		read -ra command <<< "$cmd"
		run=("$PYTHON" "${command[@]}")
	else
		read -ra command <<< "$cmd"
		run=("${launcher[@]}" "$PYTHON" "$SMOKE_DIR/demos/smoke.py" "${smoke_args[@]}" "${command[@]}")
	fi
	echo "# cd $SMOKE_DIR/demos/${FOLDERS[$i]} && ${run[*]}" > "$log"
	start=$SECONDS
	(cd "$SMOKE_DIR/demos/${FOLDERS[$i]}" && exec timeout "$TIMEOUT" "${run[@]}") < /dev/null >> "$log" 2>&1 &
	pid=$!
	trap 'kill "$pid" 2> /dev/null; echo; echo "Interrupted: $name stopped."; exit 130' INT TERM
	while kill -0 "$pid" 2> /dev/null; do  # live elapsed time on the progress line
		[ -t 1 ] && printf "\r[%2d/%d] %-50s ...   %s" "$k" "$TOTAL" "$name" "$(hms $((SECONDS - start)))"
		sleep 2
	done
	wait "$pid"
	code=$?
	elapsed=$((SECONDS - start))
	[ -t 1 ] && printf "\r[%2d/%d] %-50s " "$k" "$TOTAL" "$name"
	n_run=$((n_run + 1))
	if [ "$code" -eq 0 ]; then
		STATUS["$name"]=OK; n_ok=$((n_ok + 1)); printf "OK    %s\n" "$(hms "$elapsed")"
	else
		STATUS["$name"]=FAIL; n_fail=$((n_fail + 1)); FAILED+=("$name")
		reason="exit $code"; [ "$code" -eq 124 ] && reason="timeout ${TIMEOUT} s"
		printf "FAIL  %s  (%s)  %s\n" "$(hms "$elapsed")" "$reason" "$log"
	fi
done

# --- Summary ---------------------------------------------------------------------------------------------------------
echo "----------------------------------------------------------------------------------------------------"
echo "$n_ok passed, $n_fail failed, $n_skip skipped ($n_run run) in $(hms $((SECONDS - start_all)))."
for name in "${FAILED[@]}"; do echo "  FAIL $name: tail -n 40 $LOG_DIR/${name//\//__}.log"; done
[ "$n_fail" -eq 0 ]
