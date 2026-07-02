# 🏠 House Price Prediction System
**AlgoHub Software House — Machine Learning Internship Program (Week 1)**

A machine learning project that predicts residential house prices using property features such as bedrooms, bathrooms, house size, and zip code.

---

## 📌 Project Objective
Build a complete end-to-end regression project that:
- cleans and prepares housing data,
- trains multiple ML models,
- selects the best-performing model,
- saves trained artifacts,
- and provides a simple **Streamlit web app** for predictions.

---

## 📊 Dataset Summary
- **File:** `data/house_data.csv`
- **Target column:** `price`
- **Input features used in final model:**
  - `beds`
  - `baths`
  - `size`
  - `zip_code_freq`
  - `beds_baths_total`

### Raw columns
| Column | Description |
|---|---|
| beds | Number of bedrooms |
| baths | Number of bathrooms |
| size | House size in square feet |
| zip_code | Property location |
| price | House sale price |

---

## 🧹 Preprocessing Steps
1. Removed duplicate rows.
2. Removed missing values.
3. Filtered invalid rows where beds, baths, size, or price were zero/negative.
4. Removed price outliers using the **IQR method**.
5. Created new features:
   - `beds_baths_total = beds + baths`
   - `zip_code_freq = frequency encoding of zip code`

---

## 🤖 Models Trained
| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Linear Regression | 182,884.72 | 242,067.36 | 0.5735 |
| **Random Forest Regressor** | **156,850.28** | **210,494.66** | **0.6775** |

### ✅ Final Selected Model
**Random Forest Regressor** was selected because it achieved:
- lower prediction error,
- better generalization,
- and the highest R² score among tested models.

---

## 📈 EDA Outputs
The `screenshots/` folder contains:
- `correlation_heatmap.png`
- `price_distribution.png`
- `size_vs_price.png`

These visuals help explain relationships in the data and support the modeling decisions.

---

## 🛠️ Tech Stack
- **Python**
- **Pandas, NumPy**
- **Scikit-learn**
- **Matplotlib, Seaborn**
- **Streamlit**
- **Joblib**

---

## 📂 Project Structure
```bash
AlgoHub_Task1_HousePricePrediction/
├── data/
│   └── house_data.csv
├── notebooks/
│   └── eda.py
├── src/
│   ├── preprocess.py
│   └── train.py
├── screenshots/
│   ├── correlation_heatmap.png
│   ├── price_distribution.png
│   └── size_vs_price.png
├── app.py
├── model.pkl
├── zip_freq_map.pkl
├── metrics.json
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ▶️ How to Run Locally
### 1) Clone the repository
```bash
git clone <your-github-repo-url>
cd AlgoHub_Task1_HousePricePrediction
```

### 2) Create virtual environment (recommended)
```bash
python -m venv venv
```

#### On Windows
```bash
venv\Scripts\activate
```

#### On macOS / Linux
```bash
source venv/bin/activate
```

### 3) Install dependencies
```bash
pip install -r requirements.txt
```

### 4) Retrain the model (optional)
Run this command from the **project root**:
```bash
python src/train.py
```
This updates:
- `model.pkl`
- `zip_freq_map.pkl`
- `metrics.json`

### 5) Run the Streamlit app
```bash
streamlit run app.py
```
The app opens in your browser at:
`http://localhost:8501`

---

## 🌐 Streamlit App Features
- User-friendly house price prediction form
- Inputs for bedrooms, bathrooms, size, and zip code
- Estimated sale price output
- Model performance table using saved metrics

---

## 🚀 Deployment on Streamlit Cloud
1. Push the project to **GitHub**.
2. Go to [Streamlit Community Cloud](https://streamlit.io/cloud).
3. Sign in with GitHub.
4. Click **New app**.
5. Select your repository.
6. Set the main file path to:
   `app.py`
7. Deploy the app.

---

## ✅ Submission Checklist
Before submitting, make sure you include:
- Source code
- Dataset file
- Trained model files
- README
- Screenshots
- GitHub repository link
- Optional deployed Streamlit link
- Optional demo video link

---

## 👤 Author
**Your Name Here**  
Machine Learning Internship Project — AlgoHub Software House

---

## 📌 Tags
`#MachineLearning` `#Python` `#Streamlit` `#ScikitLearn` `#Regression` `#DataScience`
