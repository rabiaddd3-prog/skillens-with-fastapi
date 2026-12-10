# SkillLens: video presentation script (about 15 minutes)

> This is your recording script. Lines under **SAY** are what you speak; lines marked **ACTION** are
> what you do on screen. You do not have to memorise the text: read it calmly, in your own rhythm.
> About 130 words per minute gives roughly 15 minutes in total.

## Before you press "record"

> **ACTION — 15 minutes before recording:** open the Drive copy of the Colab notebook
> ("SkillLens_Colab.ipynb adlı not defterinin kopyası"), check that the runtime is **T4 GPU**, and choose
> **Runtime → Run all**. It needs about 10 minutes. Keep the tab open until every cell has a green tick.

> **ACTION — start the website:** in the project folder run
> `.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8000` and open `http://localhost:8000`.
> Set the language to English. Clear old data if the site still remembers a previous CV.

> **ACTION — prepare:** open the slides PDF (`04_Presentation/SkillLens_Presentation.pdf`) in full
> screen, and keep this CV text in a text file, ready to copy:
> Ayse Yilmaz - junior developer. Built a REST API with Python and FastAPI, stored data in PostgreSQL.
> Version control with Git. Coursework in data structures and algorithms.

> **ACTION — recording:** record the whole screen with your microphone on (Windows: Xbox Game Bar with
> Win + Alt + R, or OBS). Close notifications.

**Timing plan**

| Part | What | Time |
|---|---|---|
| 1 | Slides: the question, the models, the results | about 7 min |
| 2 | Google Colab: the models running | about 3.5 min |
| 3 | The website, live | about 4 min |
| 4 | Back to the slides: conclusion | about 0.5 min |

---

## PART 1 — The slides (about 7 minutes)

### Slide 1 — Title

**SAY:**
Hello, my name is Rabia Demir, and this is my Natural Language Processing project, SkillLens. The
question behind it is simple: what does a job ad really ask for? I compared deep learning models that
extract skills from job ads, adapted them with full fine-tuning, LoRA and pruning, and used the best
one in a career application. First I will explain the project with the slides, then run the models
on Google Colab, and finally show the website live.

### Slide 2 — One job ad, one CV

**SAY:**
Imagine Ayşe, a junior developer. She reads a job ad and asks: which tools and tasks does it need,
what do I already have, and what should I learn first? The problem is that the same requirement is
written in many ways: "Postgres", "PostgreSQL" and "relational databases". Keyword search is not
enough; we need a model that reads the text in context.

### Slide 3 — The NLP task

**SAY:**
Technically, this is a sequence labelling task, from the same family as named entity recognition.
Every word receives one of three tags: B for the beginning of a span, I for inside, and O for
outside. There are two kinds of spans. A Skill is something you do, usually a long verb phrase, like
"working on a cloud-based application". Knowledge is a body of information, usually a short name of a
tool or language, like "Docker". Because the two types can overlap on the same words, every model has
two output heads, one for each type. And the evaluation is strict: a span is counted as correct only
if both of its boundaries and its type are exactly right.

### Slide 4 — SkillLens in five steps

**SAY:**
Here is the application in one picture: the user gives a CV, the model reads a job ad, a short quiz
checks the claimed skills, every job gets an explained score, and the gaps become a learning roadmap.
I will show all five steps live at the end of the video, so let me now go under the hood.

> **ACTION:** skip slides 5 to 9 (the app screenshots) and go directly to slide 10, "Data: SkillSpan".

### Slide 10 — Data: SkillSpan

**SAY:**
The dataset is SkillSpan, published at NAACL 2022, with English job postings annotated with Skill and
Knowledge spans. It is available on Hugging Face. It has 4,800 training sentences, 3,174 validation
sentences and 3,569 test sentences. I used the validation set to choose the best checkpoint, and I
used the test set only once, at the very end, so the final scores are fair.

### Slide 11 — The benchmark pipeline

**SAY:**
This diagram shows the workflow. The data becomes two BIO label layers; then come the models and
adaptation techniques, which I will explain next; and every model goes through exactly the same
evaluation, including three seeds and 5-fold cross-validation. The best model is used in the
application.

### Slide 12 — Model A: BiLSTM

**SAY:**
The first model is a BiLSTM, trained from scratch. Reading the diagram from the bottom: each word
becomes a 100-dimensional embedding. Then one LSTM reads the sentence from left to right and another
from right to left, so every word sees both its left and its right context. That matters here,
because you often need the next words to know where a skill phrase ends. The LSTM gates help it keep
information across long sentences. On top are the two output heads; the loss is the sum of both
cross-entropy losses. It has 1.1 million parameters, and its weakness is that it learns the language
only from 4,800 sentences.

### Slide 13 — Model B: DistilBERT

**SAY:**
The second model uses transfer learning. DistilBERT is a smaller version of BERT, made with knowledge
distillation: it has six transformer layers and about 66 million parameters, and it was already
pretrained on large amounts of English text. Words are split into subwords, for example "PostgreSQL"
becomes "Post", "gre" and "SQL", so there are no unknown words. I put the label on the first subword
and ignore the others in the loss. Inside, self-attention lets every word look at all the other words
of the sentence at once. With full fine-tuning, every weight of the model is updated for our task.
I used the cased version, because capital letters carry meaning in names like C#, SQL or iOS.

### Slide 14 — Adaptation 1: LoRA

**SAY:**
Full fine-tuning updates 66 million weights. LoRA, a parameter-efficient fine-tuning method, asks:
do we really need all of them? In LoRA the pretrained weight matrix W is frozen. Next to it we add two
small matrices, A and B, with rank r equal to 8, and only these are trained. The output becomes W x
plus alpha over r times B A x. B starts at zero, so training starts exactly from the pretrained
model. I added LoRA to the query, key, value and output projections of attention. The result: only
299,526 trained weights, which is 0.46 percent of the model. And after training, B A is merged into W,
so there is no extra cost when the model is used.

### Slide 15 — Adaptation 2: Pruning and BiLSTM-CRF

**SAY:**
The second adaptation is magnitude pruning: I took the fine-tuned DistilBERT, ranked the encoder
weights by their absolute value, and set the smallest 30, 50, 70 and 90 percent to zero, without
retraining. This shows how many weights the task really needs. On the right is a stronger baseline,
to be fair to the BiLSTM: a character-level BiLSTM for every word, so it can read names like C#, and a
CRF layer, which chooses the whole label sequence together and avoids invalid transitions, such as an
I right after an O. The best sequence is found with the Viterbi algorithm.

### Slide 16 — How we measure

**SAY:**
Precision tells us how many of the predicted spans are correct, recall how many of the real spans we
found, and F1 is their harmonic mean. I also report token accuracy, confusion matrices, ROC and AUC
from the predicted probabilities, and latency. To check that the results are not luck, I used 5-fold
cross-validation: the training and validation data were joined, 7,974 sentences, and split into five
parts. Each time, four parts are used for training and one for testing, and the test split is never
touched.

> **ACTION:** skip slide 17; you will show the same comparison live on the website.

### Slide 18 — Who reads the ad best?

**SAY:**
On the test set, DistilBERT reaches an F1 of 0.530, and the BiLSTM 0.400. LoRA reaches 0.487 while
training less than half a percent of the weights. Adding characters and a CRF raises the BiLSTM to
0.448, but it still does not reach DistilBERT. So the gap does not come from the architecture alone,
it comes from pretraining. For every model, Skill spans are the hard part, because they are long and
their boundaries are vague.

### Slide 19 — Inside the predictions

**SAY:**
Token accuracy is about 95 percent for all models, which is misleading, because most words are O.
The confusion matrices show that the main error is predicting O for a span word: the models miss
requirements rather than confusing B and I. The AUC values are between 0.95 and 0.99.

### Slide 20 — Lighter models

**SAY:**
With LoRA, GPU memory during training dropped from 1,956 to 1,356 megabytes, and we keep about 92
percent of the full fine-tuning score. With pruning, 30 percent of the weights can be removed almost
for free: F1 goes from 0.530 to 0.524. At 50 percent it is 0.474, and at 70 percent the Skill head
collapses, while Knowledge partly survives. Long skill phrases need more of the model.

### Slide 21 — Seeds and 5-fold cross-validation

**SAY:**
Is this luck? In 5-fold cross-validation DistilBERT reaches 0.572, LoRA 0.506, and the BiLSTM 0.391.
The ranking DistilBERT, then LoRA, then BiLSTM is the same in every single fold, and the spread
between folds, about 0.02, is much smaller than the gaps between the models. With three random seeds
on the test set the picture is the same.

### Slide 22 — Where the best model still fails

**SAY:**
39 percent of DistilBERT's errors are boundary errors: it finds the right requirement but stops too
early, for example it misses "across multiple environments" at the end of a phrase. There are also
false positives, like "dynamic", and false negatives, like "working proficiency in developmental
toolsets".

### Slide 23 — Comparison with published results

**SAY:**
In published SkillSpan results, BERT-base reaches 57.7 and JobBERT 59.2; our DistilBERT reaches 53.8
over three seeds. The comparison is not one-to-one: their test set includes a non-public source, and
their models are larger. Ours were trained on a 4-gigabyte laptop GPU.

### Slide 24 — Live demo on Google Colab

**SAY:**
Now let me show the code running on Google Colab.

> **ACTION:** switch to the browser tab with the Colab notebook (already run). Open the **Table of
> contents** on the left (the list icon).

---

## PART 2 — Google Colab (about 3.5 minutes)

### Setup

> **ACTION:** click **Setup** in the table of contents. Point at "Tesla T4" and "GPU: True" in the output.

**SAY:**
This is the simulation notebook, running on a Tesla T4 GPU. It clones the project from GitHub and
installs the libraries. QUICK is set to True, so it uses fewer epochs and finishes in about ten
minutes; with False it uses the settings of the report.

### Dataset

> **ACTION:** click **Dataset: SkillSpan**. Point at the example sentence with its tags.

**SAY:**
Here SkillSpan is loaded from Hugging Face. You can see an example sentence: every word has a Skill
tag and a Knowledge tag, for example "Docker" is B for Knowledge.

### Training

> **ACTION:** click **Training**. Scroll slowly through the BiLSTM epochs, then DistilBERT, then LoRA.
> Stop at the line with "trainable 299,526 of 65,490,438 (0.46%)".

**SAY:**
First the BiLSTM: the validation F1 rises epoch by epoch and the best checkpoint is kept. Then
DistilBERT with full fine-tuning: after just one epoch it is already far ahead, which is the power of
pretraining. And LoRA: only 299,526 of 65 million weights are trainable, 0.46 percent, with clearly
lower GPU memory.

### Test-set evaluation

> **ACTION:** click **Test-set evaluation**. Point at the precision / recall / F1 table.

**SAY:**
Now the models are evaluated on the test set: precision, recall and F1 for Skill, Knowledge and
overall, and the latency per sentence. Because this is the quick run, the scores are a little lower
than in the report, but the ranking is the same: DistilBERT first, then LoRA, then the BiLSTM.

### Confusion matrix, ROC and pruning

> **ACTION:** click **Token accuracy, confusion…**. Show the confusion matrices, then the ROC curves,
> then scroll to the "pruned 30% / 50%" lines.

**SAY:**
The confusion matrices: the biggest errors are span words predicted as O. The ROC curves, with AUC
close to one. And pruning: 30 percent costs very little; at 50 percent the drop is clear.

### 5-fold cross-validation

> **ACTION:** click **5-fold cross-validation**. Show the plot and the per-fold scores.

**SAY:**
This is the 5-fold cross-validation. Each point is one fold. Cross-validation means fifteen separate
trainings, so here the notebook shows the stored results of my full run; setting RUN_CV to True
repeats it on Colab in about an hour and a half. In every fold the ranking is the same.

### Demo: the model reads a new job ad

> **ACTION:** click **Demo**. Show the job ad text in the cell, then press the **▶ run** button of this
> cell. Wait a few seconds for the output.

**SAY:**
And finally, the trained model reads a new job ad that it has never seen. Let me run the cell. It
marks "design REST APIs" and "write unit tests" as skills, Python, PostgreSQL, Docker and Kubernetes as
knowledge, and maps them to canonical skills. This is exactly what the website uses, so let me now
show the application.

> **ACTION:** switch to the website tab, `http://localhost:8000`, on the **Home** page.

---

## PART 3 — The website, live (about 4 minutes)

### Home page

> **ACTION:** stay on Home for a few seconds; point at the example ad with coloured phrases.

**SAY:**
This is SkillLens, a web application built with FastAPI and JavaScript, in English and Turkish. The
home page shows what the model sees in a job ad: orange phrases are skills, blue ones knowledge. Let me
start the assessment.

### Step 1 — CV

> **ACTION:** click **Start the assessment**. Paste the prepared CV text into the text box. Wait until
> the detected skills appear. Hover one skill to show the CV line, then remove one with its ✕.
> Click **Confirm and continue**.

**SAY:**
Step one is the CV; I will paste a short one. It is scanned with a dictionary of 66 skills and their
aliases. Every skill shows the CV line it came from, and wrong ones can be removed. I use a dictionary
here on purpose, because the model was trained on job ads, not CVs.

### Step 2 — Job

> **ACTION:** click a recommended job in the list. Point at the highlighted phrases and the table below
> them. Then, if you like, use **Paste a job ad**, paste a short ad and click **Add job** to show the
> model reading new text.

**SAY:**
Step two: the jobs are recommended by how much of each ad my CV covers. When I open a job, the
fine-tuned DistilBERT marks every skill and knowledge phrase in the ad, and each phrase is linked to a
canonical skill, for example "write SQL queries" becomes SQL. Phrases that do not match the dictionary
are not hidden; they are shown as not matched. I can also paste my own job ad, and the model reads it
in the same way.

### Step 3 — Quiz

> **ACTION:** go to the quiz step. Show the topics and the level (Junior / Mid / Senior), set the number
> of questions to 5, click **Start quiz**, answer the questions, and click **Submit answers**.

**SAY:**
Step three is a quiz, because a CV is only a claim: 225 questions on Python, C#, SQL, object-oriented
programming and algorithms, at three levels. I will answer five. The result is a score per topic, and
below 60 percent counts as weak evidence.

### Step 4 — Matches

> **ACTION:** go to Matches. Open the top job to show the per-skill labels.

**SAY:**
Step four: every job gets a score that can be explained. The combined score is half CV coverage, the
share of the job's skills found in my CV, and half quiz performance on the job's topics. For each
skill the application shows where the evidence comes from: CV and quiz, CV only, quiz only, weak, or
missing.

### Step 5 — Roadmap

> **ACTION:** open the roadmap for the top job. Point at the order of the steps, open one step to show
> its goal and free courses, and tick one step as done. Point at the PDF button.

**SAY:**
Step five: weak and missing skills become a learning roadmap, ordered by prerequisites from a graph
of 24 topics. Each step says why it is needed, gives a goal and free courses; steps can be ticked off,
and the plan can be downloaded as a PDF.

### Model comparison page

> **ACTION:** click the **Model comparison** tab at the top. Show the scores, then type or paste a short
> ad into "Try the model" and click **Compare both models**.

**SAY:**
Finally, the model comparison page shows the measured test scores of the BiLSTM and DistilBERT, and
here I can try both models on any text. When I compare them on the same ad, you can see again that
DistilBERT keeps long skill phrases together, while the BiLSTM often breaks them.

> **ACTION:** switch back to the slides and go to slide 25, "What we learned".

---

## PART 4 — Conclusion (about 30 seconds)

### Slide 25 — What we learned

**SAY:**
To conclude: first, the pretrained DistilBERT clearly outperforms the BiLSTM, and a CRF narrows the
gap but does not close it. Second, LoRA reaches 0.487 F1 while training only 0.46 percent of the
weights. Third, about 30 percent of the weights can be pruned almost for free. And fourth, the ranking
is stable across seeds and all five folds. The main limitations are that skill boundaries remain
hard, everything ran on one laptop GPU, LoRA was run with one seed, and pruning was done without
retraining. Thank you for watching.

> **ACTION:** stop the recording.

---

## Tips for the recording

- Speak slowly; pausing for a second when you change slide or tab makes the video easier to follow.
- If you make a mistake, just pause, take a breath and repeat the sentence; you can cut it later, or
  keep it: a small slip is normal in a demo.
- If the Colab session has disconnected before recording, the outputs are still visible; only the
  demo cell needs the runtime. In that case just show its saved output instead of running it.
- Keep the video under the length the instructor asked for; if you are over time, shorten Part 1 by
  skipping slides 19 and 22, or the model comparison page.
