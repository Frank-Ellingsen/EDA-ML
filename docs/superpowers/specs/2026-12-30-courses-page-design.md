# Courses page: design

**Why:** guide the user through their own course folder: find the material, ask about it, practise, and use its data in the app. Approved in the conversation on 30 December 2026.

**Approach:** a new page in this app, not a separate program. Alternatives were extending the existing `rag_app` in the course folder (PDF only, no practice) and a separate tutor app (would repeat the search, the models and the data pages).

## What the user sees
1. Choose a course. The folder is suggested from `EDA_ML_KNOWLEDGE` and can be changed on the page.
2. **Lessons:** the course files in order, shown in the app. Power BI files are only listed.
3. **Practise:** pick an exercise and a task. Hints come in steps: where to read, a nudge in words, the functions needed, the outline of the code. Then comments on pasted code. The course solution is shown only on request.
4. **Ask:** answers from this course's PDFs, notebooks, SQL, Excel, Word and PowerPoint, with sources. Solutions are left out unless switched on.
5. **Data files:** opens a file in the rest of the app.

## Rules
- Read-only. Nothing in the folder is run, changed or added to. A data file is copied to `data/uploads/` first, because the app keeps its cache next to the file.
- Skipped: hidden files and folders, folders starting with `_`, code projects, environments, keys, `.env`, emails, archives and links to other places.
- Courses, copies and exercise/solution pairs are found from the folder structure, file size, file content and general words such as "solution". No course names in the code.
- What can be worked out by rules is not left to the language model: functions, outline, syntax check. The model's text is cleaned for lines from the solution.
- Course text is kept in memory only. It is not written to disk or git.

## Not included
Running the user's code, reading inside `.pbix`, video, progress tracking.
