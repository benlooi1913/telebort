# Activity 06 — Regression

> **🛠️ Stack for this lesson** — Python / scikit-learn / pandas / matplotlib · runs in Google Colab.
> 📥 Template: [/learn/ai2/template/activity-06-regression](/learn/ai2/template/activity-06-regression)

A notebook that walks the same fit, predict, score pattern across three tables: a toy table that follows an exact rule, an income and happiness survey, and a height and weight sample. Working examples show each move; you write three TODO cells that make predictions and judge a line on rows it has not seen.

**Time:** ~75 minutes (core path ~35) · **Concept:** Concept 06 — Regression

## The data

Both files ship in this folder under `data/`, so nothing is downloaded and no sign-up is needed:

| File | Rows | Columns |
|---|---|---|
| `data/income_data.csv` | 498 | `income`, `happiness` |
| `data/socr_height_weights.csv` | 300 | `Index`, `Height(Inches)`, `Weight(Pounds)` |

If you opened only the notebook in Colab, open the Files panel, create a folder called `data` and upload both files into it before you run the data cells.

## What You'll Build

| TODO | Focus | Outcome |
|------|-------|---------|
| 1 | Predict | Four labelled predictions for new x values, all on the same straight rule as the training points |
| 2 | Predict from a survey | Three labelled happiness predictions for incomes 2.0, 4.0 and 6.0 |
| 3 | Judge the line | R² and MAE (in pounds) for the height and weight model, from the **test** rows |

Each TODO cell holds an **Outcome**, a **Verify** line and a **Reflect** question. There are no commented-out answers.

## Run It

Open `activity-06-regression.ipynb` in Colab and run the cells from the top. Colab already has scikit-learn, pandas and matplotlib; locally run `python -m pip install scikit-learn pandas matplotlib` from your activated virtual environment.

## Look at the data first

Before you trust any R², look at the scatter plots. Write in your Notes doc: what do you see in the height and weight cloud, and what does that say about how far you can lean on the line? (This is a habit, not a hunt for a hidden bug: the files are real-world samples as they are.)

## Verify

- [ ] TODO 1 prints four labelled predictions that follow one straight rule.
- [ ] TODO 2 prints three happiness values that rise with income.
- [ ] TODO 3 prints R² and MAE from the test rows, each with a label, and the MAE has its unit.
- [ ] You can say what the MAE means in pounds.
- [ ] `random_state=42` is used in every split, so your numbers match your tutor's.

## Stretch

- Plot the residuals (`y_test - predictions`) and say whether they look flat or curved.
- Let linear regression fit a curve and compare the test R² with the straight line.
- Test on five different parts of the data in turn and report the mean and spread.

## 🪞 Reflect on Your Work

Answer in 2-3 sentences each, in your Notes doc.

1. **What did you learn that you didn't know before?** Name the most surprising thing.
2. **How did you collaborate with AI?** What did *you* contribute: the prompt, the check, the decision? If you used no AI, what was hardest alone?
3. **How do you know your code works?** One specific thing you did to confirm (a hand-checked point, a plot you read).

## Submit

Put the shared Colab link in your Telebort Notes doc, submit the link to your Notes doc, then **Mark as Complete**.

<!-- claude-template-fix: readme-v3 -->
