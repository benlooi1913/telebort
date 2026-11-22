# Activity 08 — Q-Learning on FrozenLake

> **🛠️ Stack for this lesson** — Python / Jupyter notebook · runs in Google Colab.
> 📥 Template: [/learn/ai25/template/activity-08-q-learning-frozenlake](/learn/ai25/template/activity-08-q-learning-frozenlake)

The notebook ships with the environment, a random baseline, an empty Q-table, a training loop that calls your two functions, and plots. You write the Bellman update and the epsilon-greedy action selection.

**Time:** ~40 min core, ~40 min second sitting · **Concept:** Concept 08 — Q-Learning and Value Functions

---

## What You'll Build

| # | TODO | What you produce |
|---|------|------------------|
| 1 | `update_q_value` | the Bellman update applied in place to one Q-table entry |
| 2 | `select_action` | epsilon-greedy: random with probability epsilon, otherwise the best known action |

Every TODO cell states its Outcome, Verify and Reflect lines. There are no commented-out answers: read the worked cells, decide what each outcome asks for, and write the code yourself.

## Run It

1. Open `activity-08-q-learning-frozenlake.ipynb` in **[Google Colab](https://colab.research.google.com/)**.
2. GPU runtime: optional. No data and no GPU. FrozenLake is a small simulator built into Gymnasium; training for 10,000 episodes takes about a minute or two.
3. `Runtime → Run all` once. It stops at the first TODO with a `NotImplementedError` message. That is expected: fill the cell in and run on.

## Verify

Your activity is done when:

- [ ] The TODO 1 test prints that `Q(0,0)` becomes 0.0396.
- [ ] The TODO 2 test shows exploitation at epsilon 0 and varied actions at epsilon 1.
- [ ] The learning curve rises and you can read a success rate off it.
- [ ] Second sitting: the printed policy avoids the holes and your **Hole Policy** note has an episode count for smooth ice and for slippery ice.

## Stretch

Pick one and note what you tried in your Notes doc:
- Hold epsilon at 0.5 for the whole run and compare the greedy policy with the decaying run.
- Try `gamma = 0` and `alpha = 1.0` and describe what the Q-table looks like.
- Switch to the 8x8 map (`map_name='8x8'`) and see how many episodes it needs.

## 🪞 Reflect on Your Work

Answer in 2-3 sentences each, in your Notes doc. Your tutor reads these as part of grading.

1. **What did you learn that you didn't know before?** Name the most surprising thing.
2. **How did you collaborate with AI?** If you used Claude / ChatGPT / Cursor / Copilot, what part of the work did *you* contribute: the prompt, the verification, the design decision, the bug-fix? If you didn't use AI, what was the hardest thing to figure out alone?
3. **How do you know your code works?** Describe one specific thing you did to confirm it: a test you ran, a plot you read, a number you compared.

> AI is a great collaborator. Owning your thinking, verifying the output, and explaining your design choices is what *learning* looks like in this course.

## Submit

In Colab choose File ▸ Save a copy in Drive, then Share ▸ Anyone with the link can view. Paste that `colab.research.google.com/drive/…` link into your Telebort Notes doc, submit the link to your Notes doc, then click **Mark as Complete**.

<!-- claude-template-fix: readme-v3 -->
