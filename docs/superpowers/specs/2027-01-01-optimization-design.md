# Optimization

**Status:** waiting for approval

## Why
The app says what has happened and what may come. It does not say what to do with limited money, people and time. Optimization gives the best plan within the limits, shows which limit holds the result back, and what it would be worth to change it.

## Who it is for
A financial controller who knows the business but not necessarily the mathematics. The learning part starts from nothing. The other three can be used without it.

## What
A page **Optimization** under Model, with four tabs. Every tab works in the same order: data and assumptions → model → best solution → scenarios → download.

| Tab | Decides | Examples |
|---|---|---|
| 1. Linear programming | Learn and try | Two products and three machines, drawn as a picture; then whole numbers and yes/no choices |
| 2. Financial | How much money goes where | Share a budget between units with lowest and highest amounts; cover a need at the lowest cost; use scarce resources for the best margin |
| 3. Project | Who does what, and when | Staffing per period, capacity, order of activities, overtime or hired help, cost of finishing earlier |
| 4. Portfolio | What to invest in | Choose projects within a capital limit; spread money between assets for return against risk |

### 1. Linear programming, basic to advanced
Short lessons with the mathematics, a worked example, and Python code that runs as it is:
1. Variables, goal and limits. The feasible area drawn in two dimensions, with the best corner marked.
2. Standard form, slack, and why the best solution is in a corner.
3. Shadow prices and reduced costs: what one more hour or krone is worth.
4. Sensitivity: how far a number can move before the plan changes.
5. Whole numbers and yes/no choices. Why rounding can be wrong. The gap to the best possible.
6. Models that have no solution or no limit, and how to find the limits that conflict.
7. Several goals: weights, and one goal at a time.

### Shared by all tabs
- **Assumptions** are editable tables in the app, filled from the open file where it fits. They are kept in DuckDB: decisions, limits, scenarios and results.
- **Result:** the plan, the total, and for each limit how much is used and what one more unit is worth. A bottleneck is a limit that is fully used and has a value.
- **Scenarios:** change one or more limits, and compare the plans side by side. One limit can also be moved step by step, to see where more no longer helps.
- **Explained in words**, by rules and not by a language model.
- **Python code** for the exact model, to run outside the app.

### Downloads
- **Excel:** plan, limits, scenarios and assumptions, made with the Excel specialist.
- **Power BI:** tables for allocation, bottlenecks and scenarios with measures, made with the Power BI specialist. Variance = actual − budget, so overspend is positive.

## Technique
- **DuckDB** holds data and assumptions. **Python** builds the model. **HiGHS** solves it, through `scipy.optimize.linprog` and `milp`. SciPy is already installed, and includes HiGHS. Tried here with a linear and a whole-number problem.
- One engine, `src/optimize.py`: named variables, named limits, solve, read the answer. The tabs only build models for it.
- **Shadow prices do not exist for whole-number models.** There the value of a limit is found by solving again with one unit more, and the page says so.
- **Time limit and gap** for whole-number models. If the time runs out, the best plan so far is shown with its distance to the best possible.
- **Sensitivity ranges** are not given by SciPy. They are found by solving again with changed numbers.

## Risk in the portfolio
Classic risk (variance) is quadratic, and SciPy's interface to HiGHS only takes linear models. **CVaR** is used: the average loss in the worst cases, for example the worst 5 %. It is linear, and it says more about large losses. It needs a history of returns, or scenarios that the user writes in. With few periods the worst 5 % is only a handful of rows, and the page warns about that.

## Rules
- Columns are suggested from their values, never from their names, and can always be changed.
- Missing or impossible assumptions stop the calculation with a clear message. Nothing is filled in silently.
- Every answer is checked against its own limits before it is shown.
- The result is the best plan *for the numbers that were given*. It is decision support, not advice, and the page says so. A person decides.
- Past returns do not promise future returns.

## Approaches
1. **SciPy with HiGHS (suggested).** No new dependency, fast, and right for linear and whole-number models. Gives no quadratic models.
2. `highspy` directly: also quadratic, so classic variance is possible. One more dependency, and more code. Can be added later without changing the page.
3. PuLP or Pyomo: easier to read, but one more layer, and the same solver underneath.
4. OR-Tools: strongest for detailed schedules. Large, and only tab 3 would use it.

## Order
Each part is useful alone, and has its own tests, commit and push.
1. Engine, tab 1, scenarios, and Excel and Power BI downloads
2. Financial
3. Project
4. Portfolio

## Tests
Textbook problems with known answers. Random small problems checked against trying every possibility. Shadow prices checked by solving again. Models with no solution or no limit. Renamed columns. The page opened and used on two files.

## Not included
Detailed schedules with hundreds of activities and shared people (needs a constraint solver). Automatic trading or orders. Models that are not linear.
