# 📰 Fake News Detection with BERT

Detect fake news headlines and article snippets using a fine-tuned **BERT (Bidirectional Encoder Representations from Transformers)** model.  
This project trains a transformer-based text classification model and serves it via an interactive **Streamlit** web app.

---

## 🚀 Features
- **BERT-based text classification** for high accuracy.
- Custom preprocessing for cleaning and tokenizing text.
- Evaluation metrics: Accuracy, Precision, Recall, F1, ROC-AUC.
- Confusion matrix and error analysis for performance insights.
- **Streamlit app** for quick and interactive predictions.

---

## 📂 Project Structure
```bash
├── app.py # Streamlit web app
├── fake_news.ipynb # Model training and evaluation
├── /saved_bert_tokenizer
├── requirements.txt # Dependencies
├── README.md # Project documentation
└── .gitignore # Ignore large files and folders
```


---

## 🧠 Model
- **Base model:** `bert-base-uncased`
- **Fine-tuned on:** Fake News dataset (`fake_news.csv`)
- **Labels:**  
  - `0` → Real news  
  - `1` → Fake news  

The trained model is hosted on [Hugging Face Hub](https://huggingface.co/Ahmad-Yezdan/fake-news-bert)

---

## 📊 Evaluation Results
| Metric       | Score   |
|--------------|---------|
| Accuracy     | 0.99    |
| Precision    | 0.99    |
| Recall       | 0.99    |
| F1 Score     | 0.99    |
| ROC-AUC      | 0.99    |

Confusion Matrix:
[[2068, 9],
[10, 2073]]

---

## 💻 Installation & Usage

### 1️⃣ Clone the repository
```bash
git clone https://github.com/Ahmad-Yezdan/fake-news-detection.git
cd fake-news-detection
```

### 2️⃣ Install dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Download the trained model
- [Hugging Face Hub](https://huggingface.co/Ahmad-Yezdan/fake-news-bert)
- Extract into:
```bash
saved_bert_model/
```

### 4️⃣ Run the Streamlit app
```bash
streamlit run app.py
```

---

## 📌 Example Prediction

### Input:
```bash
James Delingpole DELINGPOLE: ’Penises Cause Climate Change’ Progressives Fooled by Peer-Reviewed Hoax Study - Breitbart
```

### Output:
```bash
Prediction: Real (Confidence: 1.0000)
```

---

## 📦 Dataset
- Name: Fake News Dataset
- Source: [Kaggle Fake News Dataset](https://www.kaggle.com/c/fake-news)
- Contains news headlines, authors, and text labeled as real or fake.

---

## 📈 Training Process
- Train/Test Split: 80/20
- Tokenization: BERT tokenizer with max length 128
- Batch Size: 16 (train), 32 (eval)
- Epochs: 4
- Optimizer & Scheduler handled by Hugging Face Trainer
- Evaluation after each epoch; best model saved based on F1 score

---

## 🔮 Future Improvements
- Deploy on Hugging Face Spaces for free hosting.
- Extend to multi-class classification (political bias, satire, etc.).
- Add explainability with LIME/SHAP for model decisions.

---

## 🙌 Acknowledgements
- [Hugging Face Transformers](https://huggingface.co/transformers/)
- [PyTorch](https://pytorch.org/)
- [Streamlit](https://streamlit.io/)
- Dataset contributors on Kaggle
