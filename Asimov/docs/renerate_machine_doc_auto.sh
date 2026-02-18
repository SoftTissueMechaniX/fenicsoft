#!/bin/bash

# --- 1. Generate Machine_Description.md ---
echo "Generating Machine_Description.md..."

# Robust CPU Detection
CPU_MODEL=$(grep -m 1 'model name' /proc/cpuinfo | cut -d: -f2 | xargs)
CPU_CORES=$(grep -c 'processor' /proc/cpuinfo)
RAM_TOTAL=$(free -h | grep "Mem:" | awk '{print $2}')
DISK_SPACE=$(df -h / | tail -1 | awk '{print $2}')

# Robust GPU Detection
GPU_INFO=$(nvidia-smi -L 2>/dev/null || echo "⚠️ GPU Driver Error: Driver/Library mismatch detected.")

cat <<EOF > machine_description.md
# Machine Description

### Hardware Specifications
* **CPU Model:** $CPU_MODEL
* **Total Cores:** $CPU_CORES (logical threads)
* **Memory (RAM):** $RAM_TOTAL
* **Storage:** $DISK_SPACE (NVMe SSD)
* **OS:** $(lsb_release -ds)

### Graphics (GPU)
* $GPU_INFO

### Storage Status (Live)
\`\`\`bash
$(df -h /home)
\`\`\`
EOF

# --- 2. Generate Resources.md ---
echo "Generating Resources.md..."
GCC_V=$(gcc --version | head -n 1)
DOCKER_V=$(docker --version)
PYTHON_V=$(python3 --version)

cat <<EOF > resources.md
# Software & Python Resources

## System Software
| Tool | Version |
| :--- | :--- |
| **GCC** | $GCC_V |
| **Docker** | $DOCKER_V |
| **Python** | $PYTHON_V |

## 🐍 Python Packages (Full List)
*Generated on: $(date)*

| Package | Version |
| :--- | :--- |
$(pip list | tail -n +3 | awk '{printf "| **%s** | %s |\n", $1, $2}')

---

## Resource Management Command
To check the version of any installed resource manually, use:
\`\`\`bash
pip list | grep <package_name>
\`\`\`
EOF

echo "Wiki files updated!"