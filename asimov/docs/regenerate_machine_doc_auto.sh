#!/bin/bash

# --- 0. Setup & Help ---
usage() {
    echo "Usage: $0 [category] [identifier]"
    echo "Example: $0 'Workstation' 'Simulation-Rig-01'"
    echo "If no arguments are provided, it defaults to 'System' and your Hostname."
    exit 1
}

if [[ "$1" == "-h" || "$1" == "--help" ]]; then
    usage
fi

# --- 1. Smart Variable Assignment ---
system_name=${1:-"System"}
local_name=${2:-$(hostname)}

echo "Running diagnostics for $local_name: $system_name..."

# --- 2. Auto-Extract Installed Engineering Software ---
# We define common parent directories for CAE/CAD software
SEARCH_PATHS=("/opt" "/usr/local" "/var/lib")
EXTRACTED_APPS=""

echo "Searching for specialized software..."

for path in "${SEARCH_PATHS[@]}"; do
    if [ -d "$path" ]; then
        # We look for common keywords: Abaqus, Ansys, Matlab, Simulia, Dassault
        FIND_APPS=$(ls "$path" | grep -Ei "abaqus|ansys|matlab|simulia|dassault|comsol" 2>/dev/null)
        for app in $FIND_APPS; do
            EXTRACTED_APPS+="$(printf "| **%s** | Found in %s |\n" "$app" "$path")"
        done
    fi
done

# Fallback if nothing is found
if [ -z "$EXTRACTED_APPS" ]; then
    EXTRACTED_APPS="| **No CAE Software** | None detected in standard paths |"
fi

# --- 3. Generate Machine_Description.md ---
CPU_MODEL=$(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)
CPU_CORES=$(grep -c 'processor' /proc/cpuinfo)
RAM_TOTAL=$(free -h | grep "Mem:" | awk '{print $2}')
DISK_SPACE=$(df -h / | tail -1 | awk '{print $2}')

# This filter removes the hex codes and gets the specific model names
GPU_HW_LIST=$(lspci | grep -Ei 'vga|3d|display' | sed 's/.*: //; s/ (rev.*//' | sed 's/^/* /')

if [ -z "$GPU_HW_LIST" ]; then
    GPU_HW_LIST="* No discrete GPU detected"
fi

if ! nvidia-smi &>/dev/null; then
    # If the driver is broken/mismatched, report the error once
    GPU_DRV_LIST="* ⚠️ **Driver Error:** $(nvidia-smi 2>&1 | head -n 1)"
else
    # If working, list every GPU with its specific VRAM
    GPU_DRV_LIST=$(nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits | \
    awk -F', ' '{printf "* **%s** (Driver: %s, %s MB)\n", $1, $2, $3}') # $1, $2, $3 inside awk point to the comma-separated columns from nvidia-smi
fi

# Reboot Check
if [ -f /var/run/reboot-required ]; then
    REBOOT_MSG="❗ YES (System update detected)"
else
    REBOOT_MSG="No"
fi

cat <<EOF > machine_description.md
# Machine Description: $my_value ($my_arg)

### Hardware Specifications
* **CPU Model:** $CPU_MODEL
* **Total Cores:** $CPU_CORES (logical threads)
* **Memory (RAM):** $RAM_TOTAL
* **Storage:** $DISK_SPACE
* **OS:** $(lsb_release -ds 2>/dev/null || echo "Linux System")

### Graphics (GPU)
**PCIe Devices Detected:**
$GPU_HW_LIST
**Active Driver Status:**
$GPU_DRV_LIST
* **Reboot Required:** $REBOOT_MSG
EOF

# --- 4. Generate Resources.md ---
echo "Generating Resources.md..."
GCC_V=$(gcc --version | head -n 1)
DOCKER_V=$(docker --version 2>/dev/null || echo "Not Installed")
PYTHON_V=$(python3 --version)

cat <<EOF > resources.md
# Software Resources for $my_value ($my_arg)

## Engineering & Simulation Apps (Auto-Detected)
| Application | Installation Info |
| :--- | :--- |
$EXTRACTED_APPS

## System Software
| Tool | Version |
| :--- | :--- |
| **GCC** | $GCC_V |
| **Docker** | $DOCKER_V |
| **Python** | $PYTHON_V |

## 🐍 Python Packages
*Generated on: $(date +%y/%m/%d)*

| Package | Version |
| :--- | :--- |
$(pip list 2>/dev/null | tail -n +3 | awk '{printf "| **%s** | %s |\n", $1, $2}')
EOF

echo "✅ Done! Files generated for $my_value."