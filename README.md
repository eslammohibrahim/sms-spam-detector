# SMS Spam Detector

[![tests](https://github.com/eslammohibrahim/sms-spam-detector/actions/workflows/tests.yml/badge.svg)](https://github.com/eslammohibrahim/sms-spam-detector/actions/workflows/tests.yml)

I get scam texts almost every week, so I wanted to see how well a simple model can catch them. I first looked for Arabic scam messages, but couldn't find a real dataset with a license (the closest one was mostly adult spam tweets). So this one is in English, on the classic SMS Spam Collection.

On the test set it's very good: it catches 61 of 64 spam messages and flags only 2 of 452 normal ones. Then I tried it on the kind of scams people get today, and it missed most of them. That second part is the interesting one.

```text
$ python src/predict.py
SPAM  +1.03  | Congratulations! You have won a £1000 prize. Txt CLAIM to 81010 now!
ok    -0.94  | Hey, are we still meeting at 7 tonight?
ok    -0.25  | Your package could not be delivered. Update your address here: bit.ly/pkg-update
ok    -0.19  | Your bank account has been suspended. Verify your details at secure-bank-login.com
ok    -0.79  | Hi mum, I lost my phone, this is my new number. Can you send me some money?
```

I wrote these messages myself, copying the style of real scams. The number is the distance from the decision line; above 0 means spam.

## Data

[SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) (Almeida and Hidalgo, 2011), from the UCI repository, CC BY 4.0. 5,574 real English text messages, mostly from the UK, each marked spam or ham. `src/data.py` downloads a copy from Hugging Face on the first run.

I removed 415 duplicate messages (the same spam was sent to many people), leaving 5,159, of which 12.4% are spam. Split 80/10/10, stratified.

## Models

TF-IDF on words (1-2 grams, keeping "£", "$" and "!" as tokens) or characters (2-5 grams). Each model got a small search over one setting on validation.

| Model | Val precision | Val recall | Val F1 (spam) |
|---|---|---|---|
| Always "ham" | - | 0% | 0.000 |
| Naive Bayes (words) | 100% | 92.2% | 0.959 |
| Logistic Regression (words) | 93.9% | 95.3% | 0.946 |
| Linear SVM (words) | 98.3% | 92.2% | 0.952 |
| Linear SVM (characters) | 100% | 93.8% | **0.968** |

They are all close. I picked Linear SVM on characters, retrained it on train + validation, and ran it on test once.

## Results (test, 516 messages)

| | Accuracy | Precision | Recall | F1 (spam) |
|---|---|---|---|---|
| Always "ham" | 87.6% | - | 0% | 0.000 |
| Linear SVM (characters) | 99.0% | 96.8% | 95.3% | **0.961** |

![confusion matrix](reports/figures/confusion_matrix.png)

The words that push a message toward spam the most (from a logistic regression on words, which is easier to read): £, call, text, txt, free, 2, 150p, uk, mobile, www, ringtoneking, sms, stop, reply. That list says a lot about 2011 UK spam: ringtones, premium SMS numbers, "txt STOP".

## Where it fails

```text
SPAM  +0.42  | Congratulations! You won a new iPhone. Click the link to claim your prize
ok    -0.03  | URGENT: your account will be blocked today. Call us now
ok    -0.31  | Dear customer, you have a refund of $250. Confirm your card details here
```

It still catches "you won a prize". But bank warnings, refunds, parcel deliveries and "hi mum, new number" all pass as normal messages. Those scams barely existed in 2011, so the model never saw them. The 99% is real, but only for the kind of spam it was trained on. To be useful today it would need recent scam messages, ideally in Arabic too.

## Run it

```bash
pip install -r requirements.txt
python src/train.py      # downloads the data, compares the models, saves models/ and reports/
python src/predict.py    # example messages, or pass your own
pytest -q
```
