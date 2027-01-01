# From data to decision: Decide, neural networks, and uncertainty

**Status:** approved

## Why
The app describes, tests and predicts. It stops before the question a controller is asked: *what should we do?* The Optimization page answers it, but only for a model that someone types in. Nothing leads from an open file to a recommended action.

## What the test of the data files showed
- About half of the files in `data/` are worksheets with data, notes and results side by side. The app read each as one table that was 60–90% empty. This is a fault, and is fixed separately from this design.
- The engine in Optimization gives the same answers as seven solved examples (the PDF and the course workbooks). On an eighth it finds a better plan than the course.
- No page gave an error in the first 420 page views (26 files). A full run on all files follows when the worksheet fault is fixed.
- Most charts are neutral. They show numbers and leave the message to the reader.

## Part 1: a new page, **Decide**
One page that reads as a story, from top to bottom. It is built from the open file:

| Step | Shows |
|---|---|
| 1. The point | One sentence with the most important finding, and the number behind it |
| 2. What happened | One chart with one message |
| 3. Why | The groups or drivers behind it, and what is not explained |
| 4. What comes | A forecast or a prediction, with its uncertainty |
| 5. What you can do | Two to four actions, each with effect, cost, risk and what it rests on |
| 6. Your decision | Accept, change or reject, with a reason. Kept in DuckDB, and compared with what happened later |

**The actions are calculated, never invented by a language model.** What is offered depends on the data:

| The file has | Action |
|---|---|
| A yes/no outcome | Who to contact first, and where to stop, from chance × value − cost and how many you have time for |
| A number to influence | What a change in a column you can control is expected to give, within values seen in the data |
| Budget and actual | What must change for the year to end on budget, shared out with the Optimization engine. Variance = actual − budget, overspend positive and red |
| A series over time | The gap to a goal, and when it is likely to be passed |
| Groups | Which few groups to work on, and the effect of lifting them to the median |
| Ratings with text | Which themes pull the rating down most |

- The user says which columns can be changed. Age cannot, price can. The app suggests, but does not decide.
- A pattern is not a cause. Every action says whether it rests on a test, a model or only a pattern, and a pattern gets a suggestion to try it out first (A/B testing).
- The local language model is optional. It puts the calculated facts into words, asks critical questions, and argues against the recommendation. Each number in its text is checked against the facts, and a text with an unknown number is not shown.

### Charts that tell a story
A shared style for this page, which the rest of the app can take up later. The ideas are general good practice in the spirit of *Storytelling with Data*. No text or figures are copied from the book.
- The title says the finding, and the subtitle says what is measured
- One colour for the point, grey for the rest
- Text at the line or bar, and no legend where it can be avoided
- A short note where something happened
- Sorted by size, and no more than one message per chart
- A switch between *explore* (everything) and *explain* (one message)

## Part 2: a tab **Neural networks** under Machine learning
Follows the topics of the course PDF in own words, with own figures:
1. From logistic regression to one node: weighted sum, then activation. Sliders for weights and bias.
2. The network: layers, nodes, and a counter for weights and biases
3. Activation functions side by side
4. Training one step at a time: start, forward, loss, adjust, repeat. The loss curve is drawn as it goes, on a small lemonade example made by the app.
5. Deep learning in brief: which type for images, sequences and text, and when to use a model someone has already trained

Then **try it on your file**: `MLPClassifier` or `MLPRegressor` from scikit-learn, which is already installed. Always compared with a simple model and a random forest, with the gap between training and test. The page says when the network is not worth it, which is common for tables with few rows.

No PyTorch or TensorFlow: several GB, and no gain for tables on a CPU.

## Part 3: Optimization, what the PDF has and the app lacks

| Topic in the PDF | Today | Suggested |
|---|---|---|
| LP, whole numbers, shadow prices, sensitivity, several goals | Yes | Add the two-service example as a lesson |
| Choosing projects | Money for two years | Any number of limits, such as people and hours |
| Uncertain costs | No | **Monte Carlo**: the chance that the plan goes over budget, and which projects are chosen in most of the futures |
| Robust and chance limits | No | A plan that stays within budget in, for example, 95% of the futures, and what that safety costs |
| Non-linear models | No | A lesson with the derivative, and the best price when demand falls with price |
| Portfolio by variance | CVaR only | Variance beside it, with SciPy |
| Assign jobs to people and days | No | A task of its own, checked against the three solved workbooks |
| How the solver works | In brief | Simplex, interior point and branch and bound, in pictures |
| Which tool to choose | No | A short guide: SciPy, OR-Tools, Pyomo, CVXPY, Excel Solver, OpenSolver |
| Log of runs | Saved models | Every decision, in the same log as Decide |

Routes with many vehicles, power flow and genetic algorithms are in the course files, but are left out. They need a solver of their own and are far from financial control.

## Approaches
1. **A new page that uses what is there (suggested).** Decide collects scan, models, forecasts and Optimization. Little is duplicated, and each page still works alone.
2. Recommendations on every page. Closer to the work, but spread out, and nobody sees the whole.
3. Let the language model write the recommendations. Quick to build, but the numbers cannot be trusted, and the answer changes each time.

## Order
Each part has its own tests, commit and push.
1. Decide, with the story charts and the decision log
2. Optimization: uncertainty and assigning jobs, then the rest of the table
3. Neural networks

## Tests
- Every action is checked against made-up data where the right answer is known, and on renamed columns
- Every file in `data/` is opened on the new page: it must give a sensible story, or say plainly that the file does not support one
- The jobs are checked against the solved workbooks, and uncertainty against results that can be calculated by hand
- The gradient in the training lesson is checked against a numerical one

## Files
The data files, course workbooks and PDFs are third-party material. They are used for testing on this machine and are never committed. Tests in the repo make their own data.
