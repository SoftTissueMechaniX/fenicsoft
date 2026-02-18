Here is the complete guide translated into English and optimized for clarity.

---

# 🛠 How to Use & Manage Jobs

## 1. Running Simulations

### Abaqus

To prevent a license from being locked indefinitely by a non-converging calculation, use the `timeout` command.

```bash
# Limit to 12 hours (12h) with 16 CPUs
timeout 12h abaqus job=myfile cpus=16 

```

---

## 2. Docker (Containerized Jobs)

### A. Build Image (Preparation)

Before running a job, build the image from the `Dockerfile`. Use the `-t` flag to tag the image for easy identification.

```bash
# Syntax: docker build -t <image_name>:<version> -f <dockerfile_path> <context>
docker build -t dolfin:v2019.2.0.dev0 -f docker/dolfin/Dockerfile .

# Optional: Build without cache (to force package updates)
docker build --no-cache -t dolfin:latest -f docker/dolfin/Dockerfile .

# rosaly hydrogels: if you have git clone repo in Git, then:
docker build  -t rosaly_hydrogels:latest   -f ~/Documents/Git/hydrogels/docker/rosaly_hydrogels/Dockerfile   ~/Documents/Git/hydrogels

```

### B. Run Simulation (Execution)

On a backup server, we prioritize **detached mode (`-d`)**, **automatic cleanup (`--rm`)**, and **I/O redirection** to keep logs organized and persistent.

```bash
# 1. Create structure to avoid execution failure
mkdir -p source outputs/logs

# 2. Send local scripts to the server
# Option A: standard copy
scp -r ./my_local_code/* user@server:/path/to/source/
# Option B: sync only modified files (faster)
rsync -avz ./my_local_code/ user@server:/path/to/source/

# 3. Launch the container once files are in place
docker run -d --rm \
    --name "sim_$(date +%Y%m%d_%H%M)" \
    --cpus="$REQ_CPUS" \
    --memory="${REQ_MEM_GB}g" \
    --shm-size=8g \
    --mount type=bind,src=$(pwd)/source,dst=/app/source \
    --mount type=bind,src=$(pwd)/outputs,dst=/app/outputs \
    -w /app/source \
    "dolfin:v2019.2.0.dev0" \
    sh -c "timeout 24h mpirun --allow-run-as-root -np $REQ_CPUS python3 my_script.py > /app/outputs/logs/stdout.log 2> /app/outputs/logs/stderr.log"

```

#### Parameter Details:

* **`-d` / `--rm**`: Runs the job in the background and automatically deletes the container upon completion to save disk space.
* **`-w /app/source`**: Sets the **Working Directory**. Docker enters this folder before executing the command, ensuring `my_script.py` is found.
* **`--shm-size=8g`**: Increases **Shared Memory**. Essential for MPI communication between CPU cores; the default (64MB) is too low for scientific computing.
* **`--mount type=bind`**: Links host directories to the container. This ensures data written to `/app/outputs` is saved to the physical drive before the container is deleted.
* **`sh -c "..."`**: Allows the use of `>` (stdout) and `2>` (stderr) operators inside the container to isolate logs into specific files.

---

## 3. Monitoring Resources & Logs

Since jobs run in the background, use these tools to monitor progress and server health.

### Log Tracking

Follow simulation progress in real-time from your SSH terminal:

* **Errors only:** `tail -f outputs/logs/stderr.log`
* **Standard output:** `tail -f outputs/logs/stdout.log`
* **Native Docker logs:** `docker logs -f <NAME_OR_ID>`

### System Health & Termination

* **List active Docker jobs:** `docker ps`
* **List your OS processes:** `ps -u $USER`
* **Real-time monitor:** `top` or `htop` (Press `q` to exit).
* **Docker Resource Stats:** `docker stats` (Monitor CPU/RAM per container).

### Stopping / Killing a Job

| Target | Command | Note |
| --- | --- | --- |
| **Docker Job** | `docker stop <NAME_OR_ID>` | Gracefully stops the container. |
| **Docker (Force)** | `docker kill <NAME_OR_ID>` | Instant termination (use if `stop` fails). |
| **Linux Process** | `kill <PID>` | Sends a termination signal to a standard process. |
| **Linux (Force)** | `kill -9 <PID>` | Forces the OS to kill the process immediately. |

---

## 4. Maintenance & Cleanup (Server Hygiene)

Disk space is critical on backup servers. Docker does not delete unused data automatically.

| Action | Command | Note |
| --- | --- | --- |
| **Stop a job** | `docker stop <ID>` | Sends a graceful stop signal to the process. |
| **Remove Image** | `docker rmi <NAME>` | Frees disk space (only if no container is using it). |
| **Quick Cleanup** | `docker image prune` | Deletes unnamed ("dangling") images. |
| **Total Purge** | `docker system prune -a` | **Caution:** Deletes ALL unused images, volumes, and networks. |

### `timeout` Time Formats

| Symbol | Unit | Example |
| --- | --- | --- |
| **`s`** | Seconds | `timeout 300s` |
| **`m`** | Minutes | `timeout 60m` |
| **`h`** | Hours | `timeout 24h` |
| **`d`** | Days | `timeout 2d` |
