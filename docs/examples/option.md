# Derivative Pricing

This example showcases how to run parallel simulations, each with identical random streams but slightly different input data, in order to compute sensitivities to the input parameters.

{{ include_snippet("./docs/examples/src.md", show_filename=False) }}

!!! note "Optional dependencies"
    This example requires optional dependencies, see [system requirements](../index.md#system-requirements) and use e.g.:

    `pip install neworder[parallel-openmpi]` (or `parallel-mpich`, or `parallel-native` to use the system's MPI installation)

## Background

Monte-Carlo simulation is a [common technique in quantitative finance](https://en.wikipedia.org/wiki/Monte_Carlo_methods_in_finance).

A [European call option](https://en.wikipedia.org/wiki/Call_option) is a derivative contract that grants the holder the right (but not the obligation) to buy an underlying stock \(S\) at a fixed "strike" price \(K\) at some given future time \(T\) (the expiry). Similarly, a put option grants the right (but not obligation) to sell, rather than buy, at a fixed price. Thus the value \(V(T)\) of a call option at expiry is:

\[
V(T) = \text{max}\left( S(T)-K,0 \right)
\]

In order to calculate the fair value of a derivative contract one can simulate a (large) number of paths the underlying stock may take, according to current market conditions, to get a distribution of \(S(T)\) given \(S(0)\). The model assumes that the evolution of the underlying is given by the stochastic differential equation (SDE):

\[
\frac{dS}{S} = (r-q)dt + \sigma dW
\]

where \(S\) is price, \(r\) is risk-free rate, \(q\) is continuous dividend yield, \(\sigma\) is volatility and \(dW\) a Wiener process (a 1-d Brownian motion), and the value of the call option \(V\) at \(t=0\) is

\[
V(0) = e^{-rT}\mathbb{E}\big[V(T)\big]
\]

We can compute this by simulating paths to get \(S(T)\) and taking the mean. The first term above discounts back to \(t=0\), giving us the *current* fair value.

We can easily frame this derivative pricing problem in terms of a microsimulation model:

- Start with an intial \(t=0\) population of \(N\) (identical) underlying prices \(S(0)\). Social scientists might refer to this as a 'cohort'.
- Evolve each underlying path to option expiry using Monte-Carlo simulation, to get a distribution of \(S(T)\).
- Compute the value \(V(T)\) of the option for each underlying path.
- Compute the expected value of the option price and discount it back to \(t=0\) to get the result.

For this simple option we can also compute an analytic fair value under the Black-Scholes model and use it to determine the accuracy of the Monte-Carlo simulation. We also demonstrate the capabilities *neworder* has in terms of sensitivity analysis, by using multiple processes to compute finite-difference approximations to the following risk measures:

- delta: \(\Delta=\frac{dV}{dS}\)
- gamma: \(\Gamma=\frac{d^2V}{dS^2}\)
- vega: \(\frac{dV}{d\sigma}\)

## Implementation

!!! tip "Multiprocessing vs multithreading"
    While this example focusses on a parallel implementation using multiple processes via MPI, an equivalent implementation using
    multiple threads in a single process is also provided. See `examples/option/black_scholes_mt.py` and `examples/option/run_mt.py`.

We use an implementation of the Monte-Carlo technique described above, and also, for comparison, the analytic solution.

Additionally, we compute some market risk: sensitivities to the underlying price and volatility. In order to do this we need to run the simulation multiple times with perturbations to market data. To eliminate random noise we also want to use identical random streams in each simulation. The model is run over 4 processes in the MPI framework to achieve this.

The `run_mpi.py` file sets up the run, providing input data, constructing, and the running the model. The input data consists of a `dict` describing the market data, another describing the option contract, and a single model parameter (the number of paths).

{{ include_snippet("examples/option/run_mpi.py")}}

### Constructor

The constructor takes copies of the parameters, and defines a simple timeline \({0, T}\) corresponding to the valuation and expiry dates, and a single timestep, which is all we require for this example. It initialises the base class with the timeline, and specifies that each process use the same random stream (which reduces noise in our risk calculations):

{{ include_snippet("examples/option/black_scholes.py", "constructor") }}

### Modifier

This method defines the 'modifiers' for each process: the perturbations applied to the market data in each process in order to calculate the option price sensitivity to that market data. In this case we bump the spot up and down and the volatility up in the non-root processes allowing calculation of delta, gamma and vega by finite differencing:

{{ include_snippet("examples/option/black_scholes.py", "modifier") }}

### Step

This method actually runs the simulation and stores the result for later use. The calculation details are not shown here for brevity (see the source file):

{{ include_snippet("examples/option/black_scholes.py", "step") }}

### Check

Even though we explicitly requested that each process has identical random streams, this doesn't guarantee the streams will stay identical, as different process could sample fewer or more variates than others, and the streams get out of step.

This method compares the internal states of each stream and will return `False` if any of them are different, which will halt the model *for all processes*.

!!! danger "Deadlocks"
    This implementation uses _blocking communication_ and therefore needs to be implemented carefully, since if some processes stop and others continue, a deadlock can occur when a running process tries to communicate with a dead or otherwise non-responsive process. The check method must therefore ensure that **all** processes either pass or fail.

In the below implementation, all samples are sent to a single process (0) for comparison and the result is broadcast back to every process, which can then all fail simultaneously if necessary.

{{ include_snippet("examples/option/black_scholes.py", "check") }}

### Finalise

The `finalise` method is called at end of the timeline. Again, the calculation detail is omitted for clarity, but the method performs two tasks:

- checks the Monte-Carlo result against the analytic formula and displays the simulated price and the simulation error, for each process.
- computes the sensitivities: process 0 gathers the results from the other processes and computes the finite-difference formulae.

{{ include_snippet("examples/option/black_scholes.py", "finalise") }}

## Execution

By default, the model has verbose mode off and checked mode on. These settings can be changed in `run_mpi.py`.

To run the model,

```bash
mpiexec -n 4 python examples/option/run_mpi.py
```

which will produce something like

```text
[no 2/4(1653350)] 1.505s INFO starting BlackScholes model run
[no 1/4(1653349)] 1.507s INFO starting BlackScholes model run
[no 3/4(1653351)] 1.528s INFO starting BlackScholes model run
[no 0/4(1653348)] 1.534s INFO starting BlackScholes model run
[py 1/4(1653349)] 1.562s INFO mc: 7.770502 / ref: 7.760108 err=0.13%
[no 1/4(1653349)] 1.562s INFO BlackScholes COMPLETED exec time=0.054979s
[py 0/4(1653348)] 1.562s INFO mc: 7.211034 / ref: 7.201286 err=0.14%
[py 0/4(1653348)] 1.562s INFO PV=7.211
[py 0/4(1653348)] 1.562s INFO delta=0.548
[py 0/4(1653348)] 1.562s INFO gamma=0.023
[py 0/4(1653348)] 1.562s INFO vega 10bp=0.034
[no 0/4(1653348)] 1.562s INFO BlackScholes COMPLETED exec time=0.028153s
[py 3/4(1653351)] 1.562s INFO mc: 7.245084 / ref: 7.235288 err=0.14%
[no 3/4(1653351)] 1.562s INFO BlackScholes COMPLETED exec time=0.034213s
[py 2/4(1653350)] 1.562s INFO mc: 6.674264 / ref: 6.665127 err=0.14%
[no 2/4(1653350)] 1.562s INFO BlackScholes COMPLETED exec time=0.057170s
```
