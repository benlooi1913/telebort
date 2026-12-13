# Activity 07 — Classification

> **🛠️ Stack for this lesson** — Python / scikit-learn · runs in Google Colab. The data is scikit-learn's built-in Iris set: nothing to download.
> 📥 Template: [/learn/ai2/template/activity-07-classification](/learn/ai2/template/activity-07-classification)

A notebook that runs KNN and a decision tree as worked examples, first on a four-point table and then on the Iris flowers. You write three TODO cells: a Naive Bayes classifier on the small table, one on Iris, and a comparison of all three.

**Time:** ~75 minutes (core path ~40) · **Concept:** Concept 07 — Classification

## What You'll Build

| TODO | Focus | Outcome |
|------|-------|---------|
| 1 | Naive Bayes, small table | `clf_nb` prints its training accuracy and predicts the class for -2, 3.5 and 0.5, in the same format as the examples |
| 2 | Naive Bayes, Iris | `iris_nb` prints its test accuracy, and the class number and species for the flower `[5, 3.5, 1.5, 0.2]` |
| 3 | Compare | One table of three test accuracies, three predictions for each of three flowers, and a line naming the best classifier |

Each TODO cell holds an **Outcome**, a **Verify** line and a **Reflect** question. There are no commented-out answers.

## Run It

Open `activity-07-classification.ipynb` in Colab and run the cells from the top. Colab already has scikit-learn, pandas and matplotlib; locally run `pip install scikit-learn pandas matplotlib`.

## Verify

- [ ] TODO 1 prints an accuracy and three predicted classes.
- [ ] TODO 2 prints a test accuracy (from `x_test`, `y_test`) and the class and species of the flower.
- [ ] TODO 3 shows one table with KNN, Decision Tree and Naive Bayes, three predictions for each sample flower, and a named best classifier (or a stated tie).
- [ ] Your Notes doc has the Vote Check, and says which classifier you would ship and why.

## Stretch

- Print a classification report for the best model and name the class it finds hardest.
- Tune K for KNN by trying several values.
- Swap the Naive Bayes variant for the one you chose for continuous measurements in the Explore step, and compare the table.

## 🪞 Reflect on Your Work

Answer in 2-3 sentences each, in your Notes doc.

1. **What did you learn that you didn't know before?**
2. **How did you collaborate with AI?** What did *you* contribute: the prompt, the check, the decision? If you used no AI, what was hardest alone?
3. **How do you know your code works?** One specific thing you did to confirm.

## Submit

Put the shared Colab link in your Telebort Notes doc, submit the link to your Notes doc, then **Mark as Complete**.

<!-- claude-template-fix: readme-v3 -->
