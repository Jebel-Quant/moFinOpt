# Using MOSEK with an LLM

Large language models (Claude, ChatGPT, Copilot and others) are good at writing
optimisation code, and MOSEK is a good partner for them: the solver is
deterministic, and it either proves a solution optimal or says why not. That
pairing goes wrong in specific, predictable ways, though. This page explains where
an LLM helps, what to watch for, and how moFinOpt is designed to catch some of it.

The short version: **let the LLM write the model, let MOSEK produce the numbers,
and check the model against something you trust before you trust the numbers.**

## Where an LLM helps

- **Translating a mandate into a model.** "Long only, at most 25 names, sector
  weights within 5% of the benchmark, 8% tracking error" maps onto
  `constraint.LongOnly()`, `constraint.MaxPositions(25)`, `constraint.GroupLimits`
  and `model.max_tracking_error(...)`. An LLM does this mapping well, and
  moFinOpt's argument checks reject most mistakes when the objects are created.
- **Writing Fusion for something new.** A cone formulation of a measure not yet in
  the library, a first draft that you then test.
- **Reading results.** Explaining which constraints bind, using
  `result.shadow_prices` and `result.attribution`, or why a problem is infeasible,
  using `OptimizationError.conflicting`.
- **Writing the tests.** Brute-force evaluators, comparisons with a second
  formulation, property checks. This is often the most valuable use.

## What goes wrong

### "Optimal" does not mean "correct"

MOSEK certifies that it solved the model it was given. It says nothing about
whether that model is the one you meant. The common LLM mistakes all produce
models that solve cleanly:

- **Sign errors.** CVaR of the *loss* $-r^\top w$, written as CVaR of the return,
  quietly selects the riskiest portfolio. Drawdowns measured on prices instead of
  cumulative returns are another.
- **Factors of two and squares.** moFinOpt's `MeanVariance(mu, risk_aversion)`
  maximises $\mu^\top w - \tfrac{\lambda}{2} w^\top \Sigma w$. The MOSEK Portfolio
  Cookbook writes $\mu^\top x - \delta\, x^\top \Sigma x$, so $\lambda = 2\delta$. An LLM
  converting between conventions can be off by a factor of 2, or put a volatility
  where a variance belongs.
- **Cone conventions.** A rotated quadratic cone in MOSEK is
  $2 x_1 x_2 \ge \lVert x_{3:}\rVert^2$, with the factor 2. Forgetting it, or putting
  the coordinates in the wrong order, gives a valid but different cone.
- **Units and periods.** Daily returns against an annual volatility target, or a
  covariance in percent squared against weights in fractions.
- **Probabilities and averages.** Dividing by $T$ where the scenarios have unequal
  probabilities, or using $T - 1$ in one place and $T$ in another.

**What to do:** check every new model against an independent reference before
using it. Evaluate the measure by brute force at the solution, compare with a
second formulation or library, or reproduce a published number. moFinOpt's own
tests do this for every measure, against hand-written Fusion models, the cookbook's
printed results and, for some estimators, skfolio.

### Invented or outdated API

LLMs mix up Fusion versions, other languages' Fusion APIs (Java, C#, C++) and
other modelling tools (CVXPY, Pyomo, JuMP). Typical symptoms are method names that
don't exist, the wrong argument order in `Expr.mul`, or solver parameter names from
another product. Most fail loudly, which is fine. The dangerous ones run: a
transposed matrix that happens to be square, or a parameter that is accepted but
means something else.

**What to do:** pin the MOSEK version in your project, give the LLM that version's
documentation, and run the code rather than reading it. In moFinOpt, prefer the
high-level objects to generated Fusion. Keep `constraint.Custom` for what the
library can't express, and review those rows like any other hand-written model.

### Solver status handled loosely

Generated code often calls `M.solve()` and reads `w.level()` without looking at
`M.getProblemStatus()` or `M.getPrimalSolutionStatus()`. An infeasible or
interrupted solve then returns numbers that mean nothing. "Feasible" (from a time
limit or MIP gap) is also not "optimal".

**What to do:** always check the status. moFinOpt does it for you: it raises
`OptimizationError` unless the solution is optimal, or merely feasible when you pass
`accept_feasible=True`. `result.status` and `result.mip_gap` say which one you
got. It also re-checks every reported solution against MOSEK's primal violation.
That check exists because MOSEK 11.2.9's presolve once reported contradictory
parallel rows as optimal (issue #129, fixed in 11.2.11), so even the solver's word
deserves checking.

### Numbers that didn't come from the solver

An LLM will happily state weights, a volatility or a Sharpe ratio it computed "in
its head", or summarise results it never saw. These numbers are often plausible and
wrong.

**What to do:** treat every number in an LLM's answer as unverified unless it came
from running code. In agent setups, have the agent call the solver and quote its
output, not paraphrase it.

### Agents that "fix" infeasibility by relaxing constraints

Given "make it solve", an agent in a retry loop may widen a bound, drop a
constraint or raise a limit until MOSEK succeeds, and then report success. The
portfolio no longer satisfies the mandate, and nothing says so.

**What to do:** constraints that come from a mandate, a regulator or a client are
not the agent's to change. Let the agent *report* infeasibility, using
`OptimizationError.conflicting`, which names an irreducible set of conflicting
constraints, and let a person decide what to relax. Shadow prices quantify the
trade-off without changing anything.

### Confidential data and secrets

- **Portfolio data is sensitive.** Holdings, trades, alpha signals and client
  mandates sent to a hosted LLM leave your control. Follow your firm's policy on
  which models and providers may see them; use synthetic data when asking for help
  with code.
- **The MOSEK licence file is a secret.** Never paste `mosek.lic` into a chat or let
  an agent read and echo it. Point MOSEK at it with `MOSEKLM_LICENSE_FILE` and keep
  it out of prompts, logs and repositories. In CI, store it as a secret, as this
  repository does.
- **Prompt injection.** Text that reaches the LLM (asset names, research notes,
  documents an agent reads) can carry instructions. An agent that can both read
  outside text and trade, email or change files needs a person in the loop.

### Licensing

Check that your MOSEK licence covers how you run it. Academic licences, for
example, are meant for non-commercial research and teaching. An agent that solves
in parallel sandboxes or on cloud machines may also need more licence tokens, or a
different licence type, than one person at a laptop.

### Reproducibility and audit

A portfolio decision has to be explainable later. "The LLM suggested it" is not an
audit trail.

**What to do:**

- Keep the generated code in version control, and pin the MOSEK and moFinOpt
  versions.
- Save the model MOSEK actually solved. Fusion's `Model.writeTask("model.ptf")`
  writes it to a file that can be inspected and re-solved later.
- Record the inputs (data snapshot, parameters) and the solver's status alongside
  the weights.

## A safe workflow

1. **Describe the problem in words first**, including units, periods and sign
   conventions, and have the LLM restate it as a formula. Check the formula, not
   just the code.
2. **Use the highest-level API that fits.** moFinOpt objects before `Custom`
   rows, and `Custom` rows before a hand-written Fusion model.
3. **Test before you trust.** For every new model: a brute-force evaluation of the
   measure at the solution, a second formulation or library, and a case with a
   known answer. Ask the LLM to write these tests, and read them.
4. **Let the solver speak.** Check the status, read numbers only from results, and
   use shadow prices, attribution and conflict sets to explain them.
5. **Keep decisions with people.** The model and its tests can come from an LLM.
   Changing a mandate's constraints, and acting on the portfolio, should not.

## Checklist

- [ ] The objective and every constraint are written down as formulas, with units.
- [ ] Signs, factors of 2 and variance-vs-volatility conventions are checked.
- [ ] The model reproduces at least one known result, or matches an independent
      formulation.
- [ ] The solver status is checked; "feasible" is accepted only on purpose.
- [ ] Every reported number comes from code that ran.
- [ ] No constraint was relaxed without a person deciding it.
- [ ] No confidential data or licence file went into a prompt.
- [ ] Code, versions, inputs and the solved model (`writeTask`) are saved.
