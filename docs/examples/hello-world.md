# Hello World

This simple example illustrates the basic model structure, how it all fits together and how it's executed by the framework.

{{ include_snippet("./docs/examples/src.md", show_filename=False) }}

## Model Definition and Execution

The framework runs a model via the `neworder.run` function, which takes an instance of a `Model` class. All models contain, at a minimum:

- a timeline, in this case `neworder.timeline.null()`, an arbitrary single step
- user-defined methods to evolve the state (`step`) and report/postprocess results (`finalise`).

Models that need random numbers, like this one, also construct a `neworder.MonteCarlo` engine, here `self.mc`.

In this example the model doesn't have an explicit discrete timeline, so for models of this type a factory is provided to construct a null timeline (a single step whose start, end and length are undefined).

!!! note "Timelines"
    In some model specifications, each individual's entire history can be constructed in a single pass, and in this type of situation a null timeline is appropriate. In more complex examples, the timeline could either refer to absolute time, or for "case-based" models (to use MODGEN parlance), the age of a cohort.

In this (rather contrived) example we have a population a who possess a sole boolean "talkative" attribute, which is initially `False`. The model randomly transitions this state, according to a given probability, and then those individuals who have become talkative say hello.

## Inputs

The input data for this model are just:

- the size of the population
- the probability of saying hello

## Implementation

Firstly we create our model class, subclassing `neworder.Model`:

{{ include_snippet("./examples/hello_world/model.py", "class") }}

and provide a constructor that initialises the base class and a DataFrame containing the population:

{{ include_snippet("./examples/hello_world/model.py", "constructor") }}

!!! note "Unique Indexing"
    The `neworder.df.unique_index()` provides a mechanism to guarantee unique indices for DataFrames, even for parallel runs. This allows individuals to be exchanged and tracked between processes without conflicting indices.

The `step` method randomly samples new values for the "talkative" attribute, using the `neworder.MonteCarlo.hazard` method

{{ include_snippet("./examples/hello_world/model.py", "step") }}

and at the end of the timeline the `finalise` method prints greetings from the talkative individuals using the `neworder.log` function, which is preferred to plain `print` statements as the output is annotated with useful context for debugging.

{{ include_snippet("./examples/hello_world/model.py", "finalise") }}

## Execution

The model is run by simply constructing an instance of our model and passing it to the `run` method:

{{ include_snippet("./examples/hello_world/model.py", "script") }}

From the command line, run the model:

```bash
python examples/hello_world/model.py
```

which should result in something like

```text
[no 0/1(1651735)] 1.717s INFO starting HelloWorld model run
[py 0/1(1651735)] 1.718s INFO Hello from 1
[py 0/1(1651735)] 1.718s INFO Hello from 3
[py 0/1(1651735)] 1.718s INFO Hello from 4
[py 0/1(1651735)] 1.718s INFO Hello from 5
[py 0/1(1651735)] 1.718s INFO Hello from 7
[py 0/1(1651735)] 1.718s INFO Hello from 9
[no 0/1(1651735)] 1.718s INFO HelloWorld COMPLETED exec time=0.000835s
```

## Understanding the workflow and the output

To get a better idea of what's going on, uncomment the line containing `neworder.verbose()` and rerun the model. The output is explained line-by-line below.

!!! note "Annotated Output"
    The `neworder.log` output is prefixed with the following information for debugging purposes. The first three, in square brackets, identify the source:

      - Source of message: `no` if logged from the framework itself, `py` if logged from python code (via the `neworder.log()` function). Apart from the start and end of the run, the former are only displayed in verbose mode. The output can be redirected or reformatted, see [Logging](../tips.md#logging).
      - the process id ('rank' in MPI parlance) and the total number of processes ('size' in MPI parlance) - in serial mode these default to 0/1.
      - in brackets, the native id of the thread that logged the message (see `neworder.thread_id()`).
      - the time elapsed since the process started, approximately.
      - the level of the message: `INFO` for the start and end of the run, `DEBUG` for other messages from the framework, and `INFO` by default for `neworder.log()`.


First the model's Monte-Carlo engine reports its seed, then the run starts:

```text
[no 0/1(1651734)] 1.802s DEBUG MonteCarlo init: seed=357325064
[no 0/1(1651734)] 1.803s INFO starting HelloWorld model run
```

The null timeline yields a single step, whose start, end and length are undefined - i.e. a single arbitrary step in which all computation is done.

The RNG seed is displayed for reproducibility, although in this configuration we explicitly requested a random seed using the `neworder.MonteCarlo.nondeterministic_stream` parameter, so each time you run the model you will get a different seed, and different results. The next output concerns the modify method which is explained in the [Option](./option.md) example.

```text
[no 0/1(1651734)] 1.803s DEBUG HelloWorld.modify()
[no 0/1(1651734)] 1.803s DEBUG defaulted to no-op Model::modify()
```

No step has been taken yet, so the model's `timestep` is `None`. Now the model takes the timeline's single step and the `step` method is called, which applies our single random transition - making some individuals "talkative". The log shows the step: its start, end and length (`dt`) are undefined (`None` and NaN), since absolute time is not important in this implementation:

```text
[no 0/1(1651734)] 1.803s DEBUG Timestep(index=1, start=None, end=None, dt=nan) HelloWorld.step()
```

and this is followed by the `check` method, which is optional and we haven't implemented:

```text
[no 0/1(1651734)] 1.804s DEBUG defaulted to no-op Model::check()
[no 0/1(1651734)] 1.804s DEBUG HelloWorld.check(): ok
```

!!! note "Checks"
    Custom data sanity checks can be run after each timestep by overriding the `check` method. The default implementation does nothing. A typical pattern would be to implement checks for debugging a model during development, then disable them entirely to improve performance using `neworder.checked(False)`. See the other examples.

We've now reached the end of our single step "timeline" so the `finalise` method is called:

```text
[no 0/1(1651734)] 1.804s DEBUG HelloWorld.finalise()
```

which in this case just prints the results:

```text
[py 0/1(1651734)] 1.804s INFO Hello from 1
[py 0/1(1651734)] 1.804s INFO Hello from 5
[py 0/1(1651734)] 1.804s INFO Hello from 8
[py 0/1(1651734)] 1.804s INFO Hello from 9
```

and finally the model reports its status and execution time:

```text
[no 0/1(1651734)] 1.805s INFO HelloWorld COMPLETED exec time=0.001538s
```

## Next steps

Try re-running the model with different input parameters, or changing the seeding strategy for reproducible results. To reproduce the exact results above replace `neworder.MonteCarlo.nondeterministic_stream` with `lambda: 874991939` where the model constructs its `MonteCarlo` engine, or just use `neworder.MonteCarlo.deterministic_independent_stream` to get consistent results for every run.

Then, check out some or all of the other examples...
