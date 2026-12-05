# App Review Sentiment Classification

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-TF--IDF_models-F7931E?logo=scikit-learn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-RNNs-FF6F00?logo=tensorflow&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-BERT-FFD21E?logo=huggingface&logoColor=black)

Three-class sentiment classification (Negative / Neutral / Positive) of Google Play app reviews, comparing TF-IDF classifiers, recurrent networks (SimpleRNN, LSTM, GRU, BiLSTM, BiGRU) and a fine-tuned `bert-base-uncased`. The notebook also adds a FAISS similarity search over the reviews and an optional LLM explanation step, wrapped in a Gradio demo.

## Highlights

- **BERT is the strongest model in the saved run:** accuracy **0.9496**, macro F1 **0.9382** on the held-out test split (5,615 reviews).
- **Random Forest is the best TF-IDF model** (accuracy 0.9127, macro F1 0.8912); BiLSTM (0.9234 / 0.9016) and BiGRU (0.9218 / 0.8991) are the best recurrent models.
- **Two runs failed to learn:** LSTM and GRU both scored accuracy 0.6411 and macro F1 0.2604, which is what always predicting the majority class (Positive) gives. Treat them as failed runs, not as evidence about the architectures.
- **Imbalanced classes:** 64.1% Positive, 22.1% Negative, 13.8% Neutral. SMOTE is applied to the TF-IDF training features for the classical models.
- **The LLM explanation did not run in the saved output:** both OpenAI calls returned a 401 (no valid key). Retrieval and BERT prediction work without a key.

## Dataset

[Google Play Store Apps (Kaggle)](https://www.kaggle.com/datasets/lava18/google-play-store-apps), file `googleplaystore_user_reviews.csv`. After dropping rows with missing text or sentiment, **37,427 reviews** remain. The target is the dataset's own `Sentiment` column, not a star rating. The data is **not included in this repo**.

## Approach

1. Clean text (lowercase, strip URLs/HTML/non-letters, stop-word removal, lemmatisation).
2. Stratified 70/15/15 split (26,198 train / 5,614 validation / 5,615 test), seed 42.
3. TF-IDF (1-2 grams, 5,000 features) + SMOTE, then five scikit-learn classifiers.
4. Five Keras recurrent models (vocabulary 10,000, length 100, early stopping on validation loss).
5. BERT fine-tuning with the Hugging Face `Trainer` (3 epochs, max length 128).
6. Sentence-transformer embeddings (`all-MiniLM-L6-v2`) in a FAISS index for similar-review retrieval, an optional GPT-4o-mini explanation, and a Gradio UI.

## Results

Test split (5,615 reviews), single run, from the saved notebook outputs.

| Model | Accuracy | Macro F1 |
|---|---|---|
| Logistic Regression | 0.8853 | 0.8510 |
| Naive Bayes | 0.7671 | 0.7118 |
| Linear SVM | 0.9001 | 0.8696 |
| Random Forest | 0.9127 | 0.8912 |
| Gradient Boosting | 0.7719 | 0.7277 |
| SimpleRNN | 0.7072 | 0.5603 |
| LSTM (collapsed) | 0.6411 | 0.2604 |
| GRU (collapsed) | 0.6411 | 0.2604 |
| BiLSTM | 0.9234 | 0.9016 |
| BiGRU | 0.9218 | 0.8991 |
| **BERT** | **0.9496** | **0.9382** |

## Caveats

- Model selection used the test split: the "best" ML model is chosen by test macro F1, and BERT's `Trainer` evaluates on the test set each epoch with `load_best_model_at_end=True`. Scores are therefore slightly optimistic.
- Each model was trained once with one seed; small differences are not meaningful.
- Labels come from the dataset, not from annotation done here and duplicate reviews were not checked for, which could inflate test scores if present.
- The FAISS index is built over all reviews, including test reviews, which is fine for the demo but not for evaluation.
- The notebook was run on Colab (T4 GPU). Results will vary slightly on other hardware.

## Project structure

```
app-review-rating-classification/
├── app_review_classification.ipynb
├── requirements.txt
└── README.md
```

## Getting started

```bash
git clone https://github.com/Mark-be4o/app-review-rating-classification.git
cd app-review-rating-classification
pip install -r requirements.txt
jupyter notebook
```

**Data.** Download `googleplaystore_user_reviews.csv` from the Kaggle link above and place it next to the notebook. **Optional LLM step:** set the `OPENAI_API_KEY` environment variable; without it the explanation cells print an "unavailable" message and everything else still runs. A GPU is recommended for the recurrent and BERT sections. Gradio is launched with `share=True`, which creates a temporary public link.

## Next steps

- Select models on the validation split and report test scores once.
- Check for and remove duplicate reviews before splitting and report per-class precision/recall.
- Repeat runs over several seeds, and investigate why LSTM/GRU collapsed (learning rate, sequence length, recurrent dropout).
- Package the Gradio demo as a standalone `app.py`.

## License

MIT, see [LICENSE](LICENSE).

## Author

Mark Ayman · [GitHub](https://github.com/Mark-be4o)
