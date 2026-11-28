
# Heuristic-Guided Backtrackable Planning for Efficient and Robust GUI Agents

A modular LLM-based GUI agent framework developed as part of a Master's thesis at the Technical University of Munich.

The framework uses online Depth-First Search (DFS) to explore GUI actions and recover from unsuccessful execution paths through backtracking. It supports experimentation with heuristic action prioritization, progress tracking, adaptive frontier management, and replanning.

## Architecture

![Baseline Architecture](docs/architecture/baseline.png)

See [System Architecture](docs/Architecture%20Pipeline.md) for the architecture and experimental extensions.

## Experimental Variants

Different variants are maintained in separate branches.

| Branch | Description |
|---|---|
| [main](../../tree/main) | Baseline DFS implementation |
| [baseline](../../tree/baseline) | Baseline evaluation configuration and results |
| [gui-order-dfs](../../tree/gui-order-dfs) | Original GUI ordering of filtered actions |
| [tracker](../../tree/tracker) | Periodic progress tracking |
| [heuristics](../../tree/heuristics) | Explicit LLM-based heuristic action scoring |
| [tracker-heuristic](../../tree/tracker-heuristic) | Combined progress tracking and heuristic scoring |
| [adaptive-frontier](../../tree/adaptive-frontier) | Adaptive reconsideration of unexplored actions |
| [replanning](../../tree/replanning) | Dynamic revision of the task plan |

Each branch contains its implementation, configuration, and experimental results.

## Setup

### 1. Install WebArena

Follow the [WebArena setup instructions](https://github.com/web-arena-x/webarena), or install the Python environment using:

```bash
git clone https://github.com/web-arena-x/webarena.git
cd webarena

conda create -n webarena python=3.10 -y
conda activate webarena

pip install -r requirements.txt
playwright install
pip install -e .
```

Install the agent's dependencies from this repository:

```bash
cd /path/to/hgbp-gui-agents
pip install -r requirements.txt
```

### 2. Configure Shopping Admin

The agent requires a running WebArena website. For Shopping Admin, load the corresponding Docker image and start the container:

```bash
docker load -i shopping_admin_final_0719.tar
docker run --name shopping_admin -p 7780:80 -d shopping_admin_final_0719
```

The Docker image must be obtained separately.

Configure the WebArena environment variables:

```bash
source scripts/set_webarena_env.sh
```

Configure the Shopping Admin base URLs for the local deployment, then generate the WebArena login state:

```bash
cd /path/to/webarena
python browser_env/auto_login.py --site_list shopping_admin
```

### 3. Configure the LLM

The agent supports Ollama-native and OpenAI-compatible inference clients.

The LLM configuration is located in:

`src/hgbp_agent/config/pipeline.json`

The default configuration uses `gpt-oss:20b` through Ollama on port `11435`.

For a remote Ollama server, establish an SSH tunnel:

```bash
ssh -N -L 11435:localhost:11434 <ssh-host>
```

For local Ollama inference, start the Ollama service and use port `11434`:

```bash
sudo systemctl start ollama
```

Model settings and inference endpoints can also be overridden through CLI arguments.

## Running the Agent

Activate the environment and start Shopping Admin:

```bash
conda activate webarena
docker start shopping_admin
```

### Single Task

From the repository root:

```bash
python src/hgbp_agent/main.py \
    --task-id 0 \
    --run-id example \
    --webarena-root /path/to/webarena
```

To save the execution logs and structured results:

```bash
TASK_ID=0
RUN_ID="$(date +%Y%m%d_%H%M%S)_${TASK_ID}"
RUN_DIR="results/experiments/run_${RUN_ID}"

mkdir -p "$RUN_DIR"

python -u src/hgbp_agent/main.py \
    --task-id "$TASK_ID" \
    --run-id "$RUN_ID" \
    --webarena-root /path/to/webarena \
    --result-json "$RUN_DIR/run_${RUN_ID}.json" \
    2>&1 | tee "$RUN_DIR/run_${RUN_ID}.log"
```

For local Ollama inference, add:

```bash
--llm-base-url http://localhost:11434
```

### Task Suite

Run a predefined WebArena task suite:

```bash
python scripts/run_suite.py experiments/suites/shopping_admin_dev.json
```

The suite runner uses the Shopping Admin reset script, which requires the configured Docker image and local WebArena installation.

The available suite configurations may differ between branches.

## Experiments and Results

- `experiments/suites/` — Benchmark task configurations.
- `results/experiments/` — Individual task executions.
- `results/logs/` — Execution and debugging logs.
- `results/suites/` — Suite results and aggregate evaluations, where available.

See [Results Documentation](results/README.md).


## License

Copyright 2026 Ammar Marzouk.

This project is licensed under the Apache License, Version 2.0.
See [LICENSE](LICENSE).

The local LLM-based fuzzy matching and unachievable-task evaluation
logic is adapted from [WebArena](https://github.com/web-arena-x/webarena)
(Apache License 2.0) to support evaluation using locally hosted LLMs.