# TrueScore

[Live website](https://levelxpp.github.io/truescore/)

**Answer 20 questions and see your score in a 180-question exam.** The test picks every question from what the last answers showed. It is built on the records of 59 million students of Brazil's national exam (ENEM): a network learnt from 86 million of their answers, and every test year was one it had never seen. The same code trains on any other exam from one CSV file, in the browser, in about ten seconds.

## Results

Every number is on students the model never saw. "Match" is the correlation between predicted and real score.

| Year | Learnt from | 20 chosen questions | Best single paper of 20 | 20 random questions | Place error, chosen (percentile points) |
|---|---|---|---|---|---|
| 2014 | 2010 to 2013 | **0.951** | 0.931 | 0.811 | 7.3 |
| 2015 | 2011 to 2014 | **0.949** | 0.930 | 0.782 | 7.4 |
| 2016 | 2012 to 2015 | **0.948** | 0.937 | 0.784 | 7.8 |
| 2017* | 2013 to 2016 | **0.942** | 0.936 | 0.785 | 8.1 |
| 2018 | 2014 to 2017 | **0.945** | 0.937 | 0.790 | 8.1 |
| 2019* | 2015 to 2018 | **0.948** | 0.939 | 0.812 | 7.8 |
| 2020 | 2016 to 2019 | **0.962** | 0.945 | 0.830 | 6.4 |
| 2021 | 2017 to 2020 | **0.956** | 0.943 | 0.843 | 6.6 |
| 2022 | 2018 to 2021 | **0.959** | 0.940 | 0.818 | 6.5 |
| 2023 | 2019 to 2022 | **0.962** | 0.944 | 0.854 | 6.3 |
| 2024 | 2020 to 2023 | **0.963** | 0.950 | 0.853 | 6.0 |

\* The published table of this year is wrong for some subjects, so those questions were refitted on 500 students of the same year. With the table as published: 2017 0.884, 2019 0.934.

The best single paper was chosen with 30,000 students of the same year, an advantage the adaptive test does not have.

What the tests showed:

- **0.965 on 10,000 students of 2024** after learning from 2009 to 2023. The predicted place is 5.9 percentile points off on average, and 82% of real scores fell inside the range given (target 80%).
- **Harder check:** predicting only marks on questions the test could not ask, 20 chosen questions reach 0.89; all 88 questions of the visible half reach 0.89.
- **Another exam:** on PISA 2022 the same one-call training reaches 0.93 from 500 students and 0.94 from 3,000. Inside single countries the median is 0.93.
- **Six of the 64 published difficulty tables are wrong.** In 2011 (science), 2013 (maths), 2017 (humanities, science, maths) and 2019 (maths), the published numbers sit beside the wrong questions. `scripts/check_tables.py` finds them by comparing the tables with real answers. They are kept out of learning.

## How it works

1. **Question model.** For a paper that is new, a small neural network predicts the chance of a right answer from a student's subject scores and the question's published numbers. It learnt from 86 million real answers. For any other exam, each question's difficulty, sharpness and guess rate are fitted by marginal maximum likelihood (3PL, EM), and subjects are joined by a multivariate normal, which also covers students who skipped a subject.
2. **Prediction.** Thousands of model students carry known abilities and full scores. Each answer reweights them (Bayes). Their weighted mean is the predicted score, and their spread gives the range.
3. **Next question.** The one with the largest expected drop in the variance of the full score.
4. **Honest range.** Its width is tuned on past students so that it holds the real score 80 times in 100.

## Use it on your own exam

```bash
pip install -r requirements.txt
python -m truescore train docs/data/sample-exam.csv --out my-test.json
```

One row per student, one column per question (1 right, 0 wrong, empty not given), optional `score`, subjects as `Physics: Q1`. The website does the same without installing anything. `my-test.json` opens there under "Open a saved test".

## Repeat the results

```bash
python scripts/prepare_enem.py RAW DATA 2009 2010 ... 2024     # Zenodo 20130840 and 18801899
python scripts/check_tables.py DATA
python scripts/new_year_test.py DATA results/new_year.json 2014 2024
python scripts/prepare_pisa.py COG.SAV QQQ.SAV PISA            # OECD, PISA 2022
python scripts/new_exam_test.py DATA PISA results/new_exam.json
python scripts/build_demo.py DATA && python scripts/build_results.py DATA
python -m pytest
```

The 2024 question table is from [calculadora_ENEM](https://github.com/pedro-mantovani/calculadora_ENEM). Everything ran on 2 CPU cores and 8 GB of memory.

## Limits

- It gives a range, not an exact rank. For some students the error is much larger than the average.
- Nobody has yet taken the short test and then the full exam. All tests replay answers from full papers.
- A single fixed paper of 20 well-chosen questions comes close (see the table), but it can only be chosen after thousands of students have sat the exam.
- The English demo has 61 questions, mostly maths, translated by us. Its accuracy for people outside Brazil is not measured.
- It must not be used for admission or any other decision about a person.

## Earlier work

Adaptive tests are used by GRE, GMAT and others. Jaloto and Primi (2024) studied an adaptive ENEM on simulated answers, subject by subject. ENEMWise is an adaptive ENEM training site that chooses practice by weak skills. What is added here: real answers, the total score, tests on later years, the table check, and training on any exam in the browser.

## Data and licence

ENEM records: INEP, prepared by Pedro Mantovani, CC BY 4.0. PISA 2022: OECD. No names or student numbers are used. The repository holds 240 anonymous answer sheets of 2024 for the replay and a 500-student sample of 2023. Font: Archivo, SIL OFL. Code: MIT.
