# Friendly, all-English UI with hover explanations

## Intent
The app has grown to twelve numbered parts in one row, in mixed Norwegian and English. A user should find the right
place by what they want to do, and understand every menu choice and term by resting the pointer on it.

## Goals
- Sidebar menu grouped by purpose, without part numbers. Every choice has a hover text: what it does, when to use it,
  what data it needs.
- Start page: "What do you want to do?", with next steps suggested from the open file.
- One line of explanation under each tab. `st.tabs` has no hover text per tab.
- Hover text on every button and download button, and on table columns with technical terms.
- Advanced settings behind "More options", with sensible defaults showing.
- All text in English: screens, glossary, charts, reports, error messages and the assistant's answers.
- Norwegian questions and Norwegian data (column names, values, dates, number formats) still work.

## Menu
| Group | Choices |
|---|---|
| (top) | Home |
| Prepare | Connect files, Data quality |
| Explore | Explore data, Business analysis, Statistics |
| Model | Machine learning, Forecasting, Text analysis, Kaggle |
| Deliver | Report, Monitoring |
| Help | AI assistant, Glossary |

## Non-goals
- No change to calculations, features or stored data formats. Variance stays actual minus budget, overspend positive.
- The MavenAnalytics tutor is a separate step after this one, with its own design.

## Approaches
1. **Sidebar menu of buttons over the existing sections (chosen).** Hover text per choice, app state and widget keys
   stay as they are, small change to the routing.
2. `st.navigation` with one file per page. Cleaner in the long run, but app.py's sections share many local variables,
   so it means a large restructuring that the user does not see.
3. Keep the radio row and only add texts. Cheapest, but a radio has one hover text for the whole row.

Language: English only, chosen by the user. No language switch, which would double every text to maintain.

## Checks
- Extend `tests/test_tooltips.py`: menu choices, buttons and download buttons need a hover text; each tab has an intro.
- A test that fails when Norwegian text remains in what the user sees, with an explicit list of allowed cases
  (words matched in data and in questions).
- The existing suite passes, and every page opens with the existing test datasets.
