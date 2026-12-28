# POLOCM

Learn symbolic action models from traces where only some action orderings are known.

**Paper** · [Learning Action Models from Partially Ordered Action Traces](https://icaps25.icaps-conference.org/program/workshops/keps-papers/polocm_for_keps.pdf)  
Chunjie Liu and Patrik Haslum · [KEPS workshop at ICAPS 2025](https://icaps25.icaps-conference.org/program/workshops/keps/)

## A small example

Consider the first four actions of [this Blocks World plan](data/goose-benchmarks/solutions/blocksworld/testing/easy/p01.plan).

```text
unstack b3 b5
putdown b3
unstack b5 b4
putdown b5
```

Suppose a log preserves the order within each unstack–putdown pair but loses the order between the two pairs. Which events could follow each other for block b5? The first action refers to b5 as a support, and the third refers to it as the block being moved. POLOCM uses such object-level information across traces to constrain missing orderings with binary integer programming. It then learns action models using an extension of LOCM2.

The file contains the ordered plan. The missing relations above illustrate the learning problem.

## Explore the implementation

| Question | Entry point |
| --- | --- |
| Where are the planning tasks and example solutions? | [Tasks](data/goose-benchmarks/tasks) and [solutions](data/goose-benchmarks/solutions) |
| How are training examples prepared? | [Trace generation](src/generate_traces.py) and [training data preparation](src/generate_training_data.py) |
| How are ordering constraints built and solved? | [POLOCM implementation](src/extract/polocm.py) |
| How are the learning methods compared? | [Experiment driver](src/experiment.py) and [baseline driver](src/experiment_baseline.py) |

## Experiment setup

Use a fresh Python environment from the repository root.

```sh
python -m pip install -r requirements.txt
python src/experiment.py --help
```

The experiment driver expects a **prepared training JSON file**, not an individual PDDL file or a raw plan. Use a fresh output directory. The following template assumes a working CPLEX executable and prepared input.

```sh
python src/experiment.py --i /path/to/training.json --o ./output/example --d 0.5 --s 42 --et 1 --ct 1 --cplex /path/to/cplex
```

- `--d` accepts values from 0 to 1 in increments of 0.1. `--s` sets the random seed.
- `--et` and `--ct` control experiment and solver parallelism.
- The learner supports CBC via `solver_path="default"`. The current command-line driver does not reliably select this fallback if CPLEX is missing. Pass the executable path explicitly when using the command above.

## Interpreting results

Trace coverage limits the actions and transitions a learner can observe. Inspect type handling and benchmark conversions before comparing models. For evaluation, keep training traces separate from traces used to test executability.
