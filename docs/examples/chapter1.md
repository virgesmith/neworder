# Chapter 1

This example is based on the example in the introductory chapter of [*Microsimulation and Population Dynamics*](../references.md). This is a simple example - a basic cohort model using continuous-time case-based simulation of mortality (only) for a homogeneous population, using a constant mortality hazard rate. In other words, age at death is sampled from an exponential distribution

\[
p(t)=\lambda e^{-\lambda t}
\]

which has a mean, i.e. life expectancy, of \(\mu=1/\lambda\).

The *neworder* implementation is as direct a port of the MODGEN model, as far as possible.

{{ include_snippet("./docs/examples/src.md", show_filename=False) }}

## Input

Here's the code that sets up and runs the model:

{{ include_snippet("./examples/chapter1/model.py") }}

## Implementation

Each individual is an instance of the `Person` class:

{{ include_snippet("./examples/chapter1/person.py", "person") }}

And the `People` model contains an array of `Person`s

{{ include_snippet("./examples/chapter1/person.py", "constructor") }}

The single timestep records each person's time of death

{{ include_snippet("./examples/chapter1/person.py", "step") }}

And when the timeline has reached the end, the `finalise` method compares the mean of the sampled times of death with the expected value:

{{ include_snippet("./examples/chapter1/person.py", "finalise") }}

Then, from the model script, this function is called, displaying the proportion of the cohort that are still alive at 10-year intervals:

{{ include_snippet("./examples/chapter1/person.py", "alive") }}

## Output

Some example output:

```text
[py 0/1(1651738)] 1.530s INFO created 100000 individuals
[no 0/1(1651738)] 1.530s INFO starting People model run
[py 0/1(1651738)] 1.581s INFO Life expectancy = 71.66 years (sampling error=0.23 years)
[no 0/1(1651738)] 1.581s INFO People COMPLETED exec time=0.050379s
[py 0/1(1651738)] 1.587s INFO Age 10 survival rate = 87.1%
[py 0/1(1651738)] 1.593s INFO Age 20 survival rate = 75.8%
[py 0/1(1651738)] 1.599s INFO Age 30 survival rate = 66.0%
[py 0/1(1651738)] 1.605s INFO Age 40 survival rate = 57.5%
[py 0/1(1651738)] 1.611s INFO Age 50 survival rate = 49.9%
[py 0/1(1651738)] 1.617s INFO Age 60 survival rate = 43.3%
[py 0/1(1651738)] 1.622s INFO Age 70 survival rate = 37.8%
[py 0/1(1651738)] 1.628s INFO Age 80 survival rate = 32.8%
[py 0/1(1651738)] 1.634s INFO Age 90 survival rate = 28.5%
[py 0/1(1651738)] 1.639s INFO Age 100 survival rate = 24.7%
```
and clearly a constant mortality rate isn't realistic as we see far more deaths at younger ages, and far less at older ages, than would be expected. The example [mortality](./mortality.md) introduces a model with a time-dependent mortality hazard rate and shows how the framework can very efficiently model this.
