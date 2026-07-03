# Architecture Pipeline

![diagram.png](diagram.png)

#### **Modules**

- Planner: LLM based module, it will take the task inputs which is the task instruction along with initial observation, the module will produce expected subtasks and some reasoning about the task.
- State Observer: A layer responsible for producing the observations of the current state, which will be provided by WebArena benchmark as well as trying to define the state id using previous actions and observations.
- DFS Controller: A module designed to run the core online DFS agent algorithm, it will be responsible for choosing whether to keep exploring on the current path, backtracking or termination.
- Completion Detector: LLM based module that will detect if the task is completed which will trigger end of the process or continuing the algorithm.
- Actions Generator: LLM based module that will choose possible relevant actions out of the full action space based on task instruction, reasoning, history of actions and observations.
- Backtracker: Will be responsible for resetting the environment for backtracking or defining an action that will cause the backtracking if possible.
- Executor: Executes the chosen action from the DFS controller using WebArena environment.
- Memory: A Layer that will be available for all modules that will keep the history of all actions, observations, reasoning, planner subtasks and failed trajectories.

#### Specifications

- Algorithm: the main algorithm that will be used initially will be based on online DFS agent algorithm with backtracking.

![algorithm.png](algorithm.png)

- Benchmark: WebArena benchmark will be used initially, can be extended later to VisualWebArena.
- LLM core: GPT-4o will be the main LLM. Qwen3/Qwen2.5 models will be used initially for setup and validation.

#### Possible Improvements

- Add Failure Detector or a Judge-like module to detect failed trajectories earlier.
- Use Planner after every failure or backtracking to rethink subtasks and general task reasoning.

#### Next phases additions

- Test on VisualWebArena and Qwen2-VL/Qwen2.5-VL models.
- Add heuristics to sort possible actions instead of trying all blindly.
- Try more benchmarks such as OSWorld.