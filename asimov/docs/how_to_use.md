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
# rosaly hydrogels: if you have git clone repo in Git, then:
git clone https://src.koda.cnrs.fr/lms1/jean-marc-allain/hydrogels.git
cd hydrogels
# Syntax: docker build -t <image_name>:<version> -f <dockerfile_path> <context>
docker build   --build-arg USER_ID=$(id -u) --build-arg GROUP_ID=$(id -g) -t rosaly_hydrogels:latest   -f docker/rosaly_hydrogels/Dockerfile  .
# test the install
mkdir logs
docker run -d --rm -u $(id -u):$(id -g) --name "test_job" --mount type=bind,src=$(pwd),dst=/app -w /app "rosaly_hydrogels:latest"  sh -c "mkdir -p /app/logs && make test > /app/logs/stdout.log 2> /app/logs/stderr.log"

```

### B. Run Simulation (Execution)

On a backup server, we prioritize **detached mode (`-d`)**, **automatic cleanup (`--rm`)**, and **I/O redirection** to keep logs organized and persistent.

**In your local terminal:**
```bash
# Send local scripts to the server
# Option A: standard copy
scp -r ./my_local_code/* user@server:/path/to/project/
# Option B: sync only modified files (faster)
rsync -avz ./my_local_code/ user@server:/path/to/project/
```

Assumin your `/path/to/project/` contains a `main.py` file and a post processing file `post_processing.py`, **in Asimov terminal:**

> Best practice is to put this in a shell file that you'd use as a launcher. A working example is provided in `demos/hydrogel_inflation`.

```bash
# Go to the location of your main file.
cd /path/to/project/
# create the logs to avoid issues
mkdir -p logs


# Launch the container once files are in place, exec allows to get errors
REQ_CPUS=4
REQ_MEM_GB=8
JOB_NAME=simulation_rosaly

docker run -d --rm \
    -u $(id -u):$(id -g) \
    --name "${JOB_NAME}" \
    --cpus="$REQ_CPUS" \
    --memory="${REQ_MEM_GB}g" \
    --shm-size=8g \
    --mount type=bind,src=$(pwd),dst=/app \
    -w /app \
    "rosaly_hydrogels:latest" \
    sh -c "mkdir -p /app/logs && exec timeout 24h mpirun -np $REQ_CPUS python3 main.py > /app/logs/stdout.log 2> /app/logs/stderr.log"

REQ_CPUS=1
REQ_MEM_GB=8
JOB_NAME=simulation_rosaly_post_processing

docker run -d --rm \
    -u $(id -u):$(id -g) \
    --name "${JOB_NAME}" \
    --cpus="$REQ_CPUS" \
    --memory="${REQ_MEM_GB}g" \
    --shm-size=8g \
    --mount type=bind,src=$(pwd),dst=/app \
    -w /app \
    "rosaly_hydrogels:latest" \
    sh -c "mkdir -p /app/logs && exec timeout 2h mpirun -np $REQ_CPUS python3 post_processing.py > /app/logs/stdout.log 2> /app/logs/stderr.log"

```

> if you have conflicts to remove due to rights because a folder has been created in the docker env, you can trick it using ` docker run --rm -v $(pwd):/app -w /app rosaly_hydrogels sh -c "rm -rf logs/"`

#### Parameter Details:

* **`-d` / `--rm`**: Runs the job in the background and automatically deletes the container upon completion to save disk space.
* **`-w /app/source`**: Sets the **Working Directory**. Docker enters this folder before executing the command, ensuring `my_script.py` is found.
* **`--shm-size=8g`**: Increases **Shared Memory**. Essential for MPI communication between CPU cores; the default (64MB) is too low for scientific computing.
* **`--mount type=bind`**: Links host directories to the container. This ensures data written to `/app/outputs` is saved to the physical drive before the container is deleted.
* **`sh -c "..."`**: Allows the use of `>` (stdout) and `2>` (stderr) operators inside the container to isolate logs into specific files.

---

## 3. Monitoring Resources & Logs

Since jobs run in the background, use these tools to monitor progress and server health.

### Log Tracking

Follow simulation progress in real-time from your SSH terminal:

* **Errors and logging only:** `tail -f outputs/logs/stderr.log` or `cat logs/stderr.log`
* **Standard output:** `tail -f outputs/logs/stdout.log` or `cat logs/stdout.log`
* **Native Docker logs while container is running:** `docker logs -f "${JOB_NAME}"`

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
| **Quick Cleanup** | `docker image prune` | Deletes unnamed ("dangling") images, i.e. images for which there are no existing container. |
| **Total Purge** | `docker system prune -a` | **Caution:** Deletes ALL unused images, volumes, and networks. |

### `timeout` Time Formats

| Symbol | Unit | Example |
| --- | --- | --- |
| **`s`** | Seconds | `timeout 300s` |
| **`m`** | Minutes | `timeout 60m` |
| **`h`** | Hours | `timeout 24h` |
| **`d`** | Days | `timeout 2d` |
