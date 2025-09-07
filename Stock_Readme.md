# 🚀 Stock Market Prediction

A **hybrid stock prediction system** using Python that combines **Random Forest** for reliable short-term predictions and an optional **LSTM neural network** for sequence-based learning.  
The model predicts whether a stock will go **UP 📈** or **DOWN 📉** tomorrow, provides a **confidence score**, a **risk level**, and even a **recommendation**.  

💡 **Use case:** Helps traders and enthusiasts make **data-driven decisions** with insights derived from historical trends and AI predictions.

---

## 🏷️ Features

- 🔹 Hybrid prediction system using **Random Forest** and optional **LSTM neural network**  
- 📊 Calculates and uses **technical indicators** (moving averages, volatility, volume ratios)  
- 📈 Predicts stock **UP / DOWN** with **confidence score**, risk level, and recommendation  
- ⚡ **Automatic feature calculation** from historical stock data via Yahoo Finance  
- 📉 **Data visualization** of feature importance (bar charts)  
- 🤖 Optional **deep learning** for improved prediction accuracy  

---

## 🛠️ Tech Stack

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/) 
[![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/) 
[![Keras](https://img.shields.io/badge/Keras-D00000?style=for-the-badge&logo=keras&logoColor=white)](https://keras.io/) 
[![Flask](https://img.shields.io/badge/Flask-000000?style=for-the-badge&logo=flask&logoColor=white)](https://flask.palletsprojects.com/) 
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org/) 
[![Matplotlib](https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge&logo=matplotlib&logoColor=white)](https://matplotlib.org/)

---

## ⚡ Installation

```bash
# Clone the repository
git clone https://github.com/manishrao0312/stock-market

# Navigate into the project folder
cd stock-market

# (Optional) Create a virtual environment and activate it
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install required libraries
pip install -r requirements.txt

# Run the app or script
python app.py  # or your main script
