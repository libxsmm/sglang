#!/usr/bin/env bash
# gemm_sweep.sh — Sweep Llama-like GEMM shapes across sfc_ca and AMX backends.
#
# Runs benchmark/bench_cpu_gemm.py for each (M,N,K) shape with three variants:
#   sfc_ca_knn      — LIBXSMM BRGEMM, kNN config predictor  (SGLANG_SFC_ROOFLINE=0)
#   sfc_ca_roofline — LIBXSMM BRGEMM, roofline predictor     (SGLANG_SFC_ROOFLINE=1)
#   amx             — sglang default (cpublas::brgemm / tinygemm)
#
# Outputs a timestamped .xlsx file (two sheets: Results + Summary) with
# TFLOPS, GB/s, latency and (for sfc_ca) K_layers and kbf (block factor).
# Requires openpyxl:  pip install openpyxl
#
# Usage:
#   bash gemm_sweep.sh [output.xlsx]
#
# Requirements:
#   An Intel Xeon host with AMX support.
#   sgl-kernel built with LIBXSMM support in the sglang venv.

set -uo pipefail

# ──────────────────────────────────────────────────────────────────────────── #
# Configuration
# ──────────────────────────────────────────────────────────────────────────── #
JOBID=${SLURM_JOBID:-0}
VENV=/path/to/sglang_sfc_ca/sglang/.venv
SGLANG_DIR=/path/to/sglang_sfc_ca/sglang
BENCH_PY=benchmark/bench_cpu_gemm.py

N_ITERS=10
THREADS=64
NUMACTL_C="0-63"
NUMACTL_M="0"

TIMESTAMP=$(date +%Y%m%d_%H%M%S)
OUT_XLS=${1:-${SGLANG_DIR}/gemm_sweep_${TIMESTAMP}.xlsx}

# (M, N, K) shapes — representative Llama-3-70B/8B FFN and attention projections
SHAPES=(
  "1000 18432 2560"
  "1000 2560  9216"
  "1000 12288 2560"
  "1000 2560  4096"
  "1000 10240 2560"
)

# ──────────────────────────────────────────────────────────────────────────── #
# Parse helpers
# ──────────────────────────────────────────────────────────────────────────── #
# Match only the benchmark table line "  TFLOPS          :   <value>" — not the
# profiler summary line "avg 27.33 TFLOPS" (which has TFLOPS at the end).
extract_tflops()  { echo "$1" | grep -P '^\s+TFLOPS\s+:' | awk '{print $(NF)}' || true; }
extract_gbs()     { echo "$1" | grep 'Effective GB/s' | awk '{print $NF}' || true; }
# Line: "  Latency / call  :    3695.05 µs"  — fields: 1=Latency 2=/ 3=call 4=: 5=<value>
extract_lat_us()  { echo "$1" | grep 'Latency / call' | awk '{print $5}' || true; }
# K_layers and kbf come from the sfc_ca verbose plan line on stderr:
#   [sfc_ca] plan M=... K_layers=X kbf=Y brcount=Z ...
extract_klayers() { echo "$1" | grep -oP '(?<=K_layers=)\d+' | head -1 || true; }
extract_kbf()     { echo "$1" | grep -oP '(?<=kbf=)\d+'      | head -1 || true; }

# ──────────────────────────────────────────────────────────────────────────── #
# Run one benchmark on the compute node via srun.
#
# Writes a small bash script to NFS (visible on both login + compute node),
# runs it via srun, then cleans up.
#
# Args: M N K backend roofline(0|1|-)
# Stdout: tflops|gbs|lat_us|klayers|kbf
# ──────────────────────────────────────────────────────────────────────────── #
run_bench() {
  local m=$1 n=$2 k=$3 backend=$4 roofline=$5

  # Build a displayable label
  local label
  if [[ "$backend" == "sfc_ca" ]]; then
    [[ "$roofline" == "1" ]] && label="sfc_ca_roofline" || label="sfc_ca_knn"
  else
    label="$backend"
  fi

  printf "  %-22s  M=%-5d N=%-6d K=%-5d  ... " "$label" "$m" "$n" "$k" >&2

  # Build the remote script on NFS so it's accessible from the compute node.
  # Use date+PID+RANDOM for uniqueness (safe for sequential calls where $$ is
  # the same in all subshells).
  local tmpf="${SGLANG_DIR}/.bench_tmp_$(date +%s%N)_${RANDOM}.sh"

  {
    echo "#!/usr/bin/env bash"
    echo "set -eo pipefail"
    echo "source '${VENV}/bin/activate'"
    echo "cd '${SGLANG_DIR}'"
    # Unset profiler vars that would pollute stdout/stderr and confuse parsing.
    echo "unset SGLANG_SFC_CA_GEMM_PROFILE"
    echo "unset SGLANG_SFC_CA_GEMM_PROFILE_EVERY"
    echo "unset SGLANG_SFC_CA_GEMM_PROFILE_PER_REQUEST"
    if [[ "$backend" == "sfc_ca" ]]; then
      echo "export LIBXSMM_X86_AMX_GEMM_STREAMING_A=1"
      echo "export LIBXSMM_X86_AMX_GEMM_STREAMING_B=1"
      echo "export SGLANG_SFC_ROOFLINE=${roofline}"
    fi
    echo "export OMP_NUM_THREADS=${THREADS}"
    echo "export KMP_AFFINITY=granularity=fine,compact,1,0"
    echo "numactl -C ${NUMACTL_C} -m ${NUMACTL_M} \\"
    echo "  python ${BENCH_PY} \\"
    echo "    --M ${m} --N ${n} --K ${k} \\"
    echo "    --backend ${backend} \\"
    echo "    --n-iters ${N_ITERS}"
  } > "${tmpf}"
  chmod +x "${tmpf}"

  local out srun_rc
  out=$(srun --overlap --jobid="${JOBID}" bash "${tmpf}" 2>&1)
  srun_rc=$?
  rm -f "${tmpf}"
  if [[ ${srun_rc} -ne 0 ]]; then
    printf "FAILED (srun rc=%d)\n" "${srun_rc}" >&2
    printf "  srun output:\n%s\n" "$(echo "${out}" | tail -8 | sed 's/^/    /')" >&2
    echo "ERROR|ERROR|ERROR||"
    return 0
  fi

  local tflops gbs lat_us klayers kbf
  tflops=$(extract_tflops  "$out")
  gbs=$(extract_gbs        "$out")
  lat_us=$(extract_lat_us  "$out")
  klayers=$(extract_klayers "$out")
  kbf=$(extract_kbf        "$out")

  printf "TFLOPS=%-8s  GB/s=%-8s  lat=%-8s µs" \
    "${tflops:-ERR}" "${gbs:-ERR}" "${lat_us:-ERR}" >&2
  [[ -n "$klayers" ]] && printf "  K_layers=%-3s kbf=%s" "$klayers" "$kbf" >&2
  printf "\n" >&2

  echo "${tflops:-ERROR}|${gbs:-ERROR}|${lat_us:-ERROR}|${klayers}|${kbf}"
}

# ──────────────────────────────────────────────────────────────────────────── #
# Main sweep
# ──────────────────────────────────────────────────────────────────────────── #
HOST=$(hostname -s)
printf "\n════════════════════════════════════════════════════════════\n"
printf " GEMM sweep  —  jobid=%s  node=%s  threads=%d\n" "$JOBID" "$HOST" "$THREADS"
printf " Output XLSX →  %s\n" "$OUT_XLS"
printf "════════════════════════════════════════════════════════════\n\n"

# Collect all results as pipe-delimited rows: M|N|K|label|tflops|gbs|lat_us|klayers|kbf
declare -a ROWS

for shape_str in "${SHAPES[@]}"; do
  read -r m n k <<< "$shape_str"
  n=$(echo $n | xargs)
  k=$(echo $k | xargs)

  printf "Shape  M=%-5d  N=%-6d  K=%-5d\n" "$m" "$n" "$k" >&2

  res_knn=$(run_bench  "$m" "$n" "$k" "sfc_ca" "0")
  res_roof=$(run_bench "$m" "$n" "$k" "sfc_ca" "1")
  res_amx=$(run_bench  "$m" "$n" "$k" "amx"    "-")

  IFS='|' read -r tf_knn  gbs_knn  lat_knn  kl_knn  kbf_knn  <<< "$res_knn"
  IFS='|' read -r tf_roof gbs_roof lat_roof kl_roof kbf_roof <<< "$res_roof"
  IFS='|' read -r tf_amx  gbs_amx  lat_amx  _       _        <<< "$res_amx"

  ROWS+=("${m}|${n}|${k}|sfc_ca_knn|${tf_knn}|${gbs_knn}|${lat_knn}|${kl_knn}|${kbf_knn}")
  ROWS+=("${m}|${n}|${k}|sfc_ca_roofline|${tf_roof}|${gbs_roof}|${lat_roof}|${kl_roof}|${kbf_roof}")
  ROWS+=("${m}|${n}|${k}|amx|${tf_amx}|${gbs_amx}|${lat_amx}||")

  printf "\n" >&2
done

# ──────────────────────────────────────────────────────────────────────────── #
# Write XLSX + print ASCII table via Python
# ──────────────────────────────────────────────────────────────────────────── #
ROWS_FILE=$(mktemp /tmp/gemm_sweep_rows_XXXXXX.txt)
printf '%s\n' "${ROWS[@]}" > "${ROWS_FILE}"

python3 - "${OUT_XLS}" "${HOST}" "${JOBID}" "${THREADS}" "${NUMACTL_C}" "${N_ITERS}" "${ROWS_FILE}" << 'PYEOF'
import sys, os
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

out_path  = sys.argv[1]
host      = sys.argv[2]
jobid     = sys.argv[3]
threads   = sys.argv[4]
numactl_c = sys.argv[5]
n_iters   = sys.argv[6]
rows_file = sys.argv[7]

# Read rows from file
rows = []
with open(rows_file) as f:
    for line in f:
        line = line.rstrip('\n')
        if not line:
            continue
        parts = line.split('|')
        # pad to 9 fields
    while len(parts) < 9:
        parts.append('')
    m, n, k, label, tflops, gbs, lat_us, klayers, kbf = parts[:9]
    rows.append({
        'M': m, 'N': n, 'K': k, 'label': label,
        'tflops': tflops, 'gbs': gbs, 'lat_us': lat_us,
        'K_layers': klayers, 'kbf': kbf,
    })

def fval(v):
    try: return float(v)
    except: return None

# ── Style helpers ────────────────────────────────────────────────────────── #
HDR_FILL   = PatternFill("solid", fgColor="1F497D")
HDR_FONT   = Font(bold=True, color="FFFFFF", size=10)
META_FILL  = PatternFill("solid", fgColor="D9E1F2")
META_FONT  = Font(bold=True, size=10)
GOOD_FILL  = PatternFill("solid", fgColor="C6EFCE")
BAD_FILL   = PatternFill("solid", fgColor="FFCCCC")
SHAPE_FILL = PatternFill("solid", fgColor="F2F2F2")
CENTER     = Alignment(horizontal="center", vertical="center")
LEFT       = Alignment(horizontal="left",   vertical="center")
thin       = Side(style="thin", color="BFBFBF")
BORDER     = Border(left=thin, right=thin, top=thin, bottom=thin)

def style_header(cell, fill=HDR_FILL, font=HDR_FONT):
    cell.fill = fill; cell.font = font
    cell.alignment = CENTER; cell.border = BORDER

def style_data(cell, align=CENTER):
    cell.alignment = align; cell.border = BORDER

def color_ratio(cell, v):
    """Green if ≥1.0, red if <0.9, else plain."""
    if v is None: return
    if v >= 1.0:   cell.fill = GOOD_FILL
    elif v < 0.9:  cell.fill = BAD_FILL

wb = openpyxl.Workbook()

# ═══════════════════════════════════════════════════════════════════════════ #
# Sheet 1: Results  (one row per shape × backend)
# ═══════════════════════════════════════════════════════════════════════════ #
ws = wb.active
ws.title = "Results"

# Metadata block
meta = [
    ("Host",     host),
    ("Job ID",   jobid),
    ("Threads",  threads),
    ("numactl",  f"-C {numactl_c}"),
    ("n_iters",  n_iters),
]
for r, (k, v) in enumerate(meta, 1):
    ws.cell(r, 1, k).fill  = META_FILL
    ws.cell(r, 1, k).font  = META_FONT
    ws.cell(r, 2, v).alignment = LEFT
HDR_ROW = len(meta) + 2

# Header
headers = ["M", "N", "K", "Backend", "TFLOPS", "GB/s", "Lat (µs)", "K_layers", "kbf"]
for c, h in enumerate(headers, 1):
    cell = ws.cell(HDR_ROW, c, h)
    style_header(cell)

# Data rows
for i, row in enumerate(rows):
    r = HDR_ROW + 1 + i
    vals = [row['M'], row['N'], row['K'], row['label'],
            row['tflops'], row['gbs'], row['lat_us'],
            row['K_layers'] or '', row['kbf'] or '']
    is_sfc = 'sfc_ca' in row['label']
    for c, v in enumerate(vals, 1):
        cell = ws.cell(r, c, v)
        style_data(cell)
        if c in (1,2,3,4): cell.alignment = LEFT
        # shade shape columns for readability
        if c in (1,2,3) and i % 3 == 0:
            cell.fill = SHAPE_FILL
        # grey out K_layers / kbf for amx
        if c in (8,9) and not is_sfc:
            cell.font = Font(color="AAAAAA", italic=True)

# Column widths
col_widths = [7, 7, 7, 16, 9, 9, 10, 9, 7]
for c, w in enumerate(col_widths, 1):
    ws.column_dimensions[get_column_letter(c)].width = w
ws.freeze_panes = ws.cell(HDR_ROW + 1, 1)

# ═══════════════════════════════════════════════════════════════════════════ #
# Sheet 2: Summary  (one row per shape, backends as column groups)
# ═══════════════════════════════════════════════════════════════════════════ #
ws2 = wb.create_sheet("Summary")

# Group rows by shape
from collections import OrderedDict
shapes = OrderedDict()
for row in rows:
    key = (row['M'], row['N'], row['K'])
    shapes.setdefault(key, {})[row['label']] = row

# Header — two rows: group label + sub-labels
BACKENDS = ['sfc_ca_knn', 'sfc_ca_roofline', 'amx']
BCOLS    = ['TFLOPS', 'GB/s', 'Lat(µs)', 'K_layers', 'kbf']  # 5 cols per sfc_ca, 3 for amx
# col layout: M N K | knn×5 | roofline×5 | amx×3 | knn/amx | roof/amx
C_SHAPE = 3
C_KNN   = C_SHAPE + 1               # 4
C_ROOF  = C_KNN   + 5               # 9
C_AMX   = C_ROOF  + 5               # 14
C_RATIO = C_AMX   + 3               # 17

r1, r2 = 1, 2
for c, h in enumerate(["M","N","K"], 1):
    ws2.merge_cells(start_row=r1, start_column=c, end_row=r2, end_column=c)
    cell = ws2.cell(r1, c, h); style_header(cell)
    ws2.cell(r2, c); ws2.cell(r2, c).border = BORDER

GROUP_FILLS = [
    PatternFill("solid", fgColor="1F497D"),   # knn
    PatternFill("solid", fgColor="375623"),   # roofline
    PatternFill("solid", fgColor="7B3C1E"),   # amx
    PatternFill("solid", fgColor="4B4E6D"),   # ratio
]
group_specs = [
    ("sfc_ca_knn",      C_KNN,   5, ['TFLOPS','GB/s','Lat(µs)','K_layers','kbf']),
    ("sfc_ca_roofline", C_ROOF,  5, ['TFLOPS','GB/s','Lat(µs)','K_layers','kbf']),
    ("amx",             C_AMX,   3, ['TFLOPS','GB/s','Lat(µs)']),
    ("vs amx",          C_RATIO, 2, ['knn/amx','roof/amx']),
]
for gi, (gname, gcol, gcnt, gsubs) in enumerate(group_specs):
    ws2.merge_cells(start_row=r1, start_column=gcol, end_row=r1, end_column=gcol+gcnt-1)
    cell = ws2.cell(r1, gcol, gname)
    cell.fill = GROUP_FILLS[gi]; cell.font = HDR_FONT
    cell.alignment = CENTER; cell.border = BORDER
    for ci, sub in enumerate(gsubs):
        sc = gcol + ci
        cell2 = ws2.cell(r2, sc, sub)
        cell2.fill = GROUP_FILLS[gi]
        cell2.font = Font(bold=True, color="FFFFFF", size=9)
        cell2.alignment = CENTER; cell2.border = BORDER

for r_idx, ((m,n,k), be_map) in enumerate(shapes.items()):
    r = r2 + 1 + r_idx
    for c, v in enumerate([m, n, k], 1):
        cell = ws2.cell(r, c, v); style_data(cell); cell.alignment = LEFT
        if r_idx % 2 == 0: cell.fill = SHAPE_FILL

    def put(col, val, as_float=True):
        v = fval(val) if as_float else val
        cell = ws2.cell(r, col, v if v is not None else val)
        style_data(cell)
        if r_idx % 2 == 0 and cell.fill == PatternFill():
            cell.fill = SHAPE_FILL
        return cell

    for gi, (gname, gcol, _, gsubs) in enumerate(group_specs[:3]):
        be = be_map.get(gname, {})
        put(gcol+0, be.get('tflops',''))
        put(gcol+1, be.get('gbs',''))
        put(gcol+2, be.get('lat_us',''))
        if gcnt := (5 if 'sfc_ca' in gname else 3):
            if gcnt == 5:
                put(gcol+3, be.get('K_layers',''), as_float=False)
                put(gcol+4, be.get('kbf',''),      as_float=False)

    # ratio columns
    tf_knn  = fval(be_map.get('sfc_ca_knn',  {}).get('tflops',''))
    tf_roof = fval(be_map.get('sfc_ca_roofline',{}).get('tflops',''))
    tf_amx  = fval(be_map.get('amx',         {}).get('tflops',''))
    for ci, (tf_x, col) in enumerate([(tf_knn, C_RATIO), (tf_roof, C_RATIO+1)]):
        ratio = round(tf_x / tf_amx, 3) if (tf_x and tf_amx and tf_amx > 0) else None
        cell = ws2.cell(r, col, ratio if ratio is not None else '')
        style_data(cell)
        color_ratio(cell, ratio)

# Column widths for Summary
widths = [7,7,7] + [9,9,10,9,7]*2 + [9,9,10] + [9,9]
for c, w in enumerate(widths, 1):
    ws2.column_dimensions[get_column_letter(c)].width = w
ws2.freeze_panes = ws2.cell(3, 4)

wb.save(out_path)
print(f"\nXLSX written to: {out_path}\n")

# ── ASCII summary table ──────────────────────────────────────────────────── #
SEP = "─" * 90
print(SEP)
print(f"  {'Shape (M,N,K)':<18}  {'sfc_knn':>8}  {'sfc_roof':>8}  {'amx':>8}  "
      f"{'knn/amx':>8}  {'roof/amx':>8}  {'Kl_knn':>6}  {'Kl_roof':>7}  {'kbf_knn':>7}")
print(SEP)

def ratio_s(a, b):
    va, vb = fval(a), fval(b)
    if va and vb and vb > 0: return f"{va/vb:.2f}x"
    return "—"

for (m,n,k), be_map in shapes.items():
    knn  = be_map.get('sfc_ca_knn', {})
    roof = be_map.get('sfc_ca_roofline', {})
    amx  = be_map.get('amx', {})
    label = f"{m},{n},{k}"
    print(f"  {label:<18}  "
          f"{knn.get('tflops','—'):>8}  "
          f"{roof.get('tflops','—'):>8}  "
          f"{amx.get('tflops','—'):>8}  "
          f"{ratio_s(knn.get('tflops',''), amx.get('tflops','')):>8}  "
          f"{ratio_s(roof.get('tflops',''), amx.get('tflops','')):>8}  "
          f"{knn.get('K_layers',''):>6}  "
          f"{roof.get('K_layers',''):>7}  "
          f"{knn.get('kbf',''):>7}")
print(SEP)
PYEOF

rm -f "${ROWS_FILE}"
printf "\nXLSX written to: %s\n\n" "$OUT_XLS"

