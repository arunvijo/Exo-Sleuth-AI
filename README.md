# Exo-Sleuth AI: The Explainable Exoplanet Hunter
## Project for the 2025 NASA Space Apps Challenge - Kochi Local Event

## Team: CosmoCoders

## Challenge: A World Away: Hunting for Exoplanets with AI

### Live Project Website: [Your GitHub Pages Link Here]

### Project Demo: [Your Presentation/Video Link Here]

## 1. Project Summary
The search for planets beyond our solar system has entered an era of big data. NASA's prolific survey missions, such as Kepler, K2, and TESS, generate a torrent of potential exoplanet signals, creating a significant data analysis bottleneck. The painstaking process of manually verifying each candidate is too slow to keep pace with the volume of discovery.

Exo-Sleuth AI is our solution to this challenge. It is an intelligent platform designed to accelerate discovery by automating the initial vetting process with a high-accuracy machine learning model. More than just an automation tool, it provides a transparent and interactive interface that empowers scientists, making it an indispensable partner in the modern astronomer's toolkit.

Our solution is built on a robust classification model trained on a unified dataset from NASA's Kepler, K2, and TESS missions. What makes Exo-Sleuth AI unique is its core focus on Explainable AI (XAI). Instead of being a "black box," our tool visualizes the key factors that lead to a specific classification, building trust and providing deeper insights for researchers and citizen scientists alike.

## 2. Key Features
High-Accuracy Automated Classification: A LightGBM model trained on harmonized NASA data to classify candidates as Confirmed Planets, Candidates, or False Positives.

Transparent & Interpretable Predictions: Utilizes the SHAP (SHapley Additive exPlanations) framework to show exactly which data features influenced the AI's decision.

Interactive Web Interface: A clean, user-friendly showcase website with an interactive mock-up that demonstrates the project's core functionality.

Built for Everyone: Designed to be useful for expert astronomers and as an educational tool for students and the public.

## 3. Technology Stack
Backend & Modeling: Python, Pandas, Scikit-learn, LightGBM, SHAP

Frontend Showcase: HTML5, Tailwind CSS, Chart.js

Deployment: GitHub Pages

NASA Datasets Used: Kepler Objects of Interest (KOI), TESS Objects of Interest (TOI), K2 Planets and Candidates.

## 4. How to Run the Code

Clone the repository:

```bash
git clone [https://github.com/your-username/exo-sleuth-ai.git](https://github.com/your-username/exo-sleuth-ai.git)
cd exo-sleuth-ai
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Streamlit application:

```bash
streamlit run code/app.py
```
## 5. Meet the Team: CosmoCoders
- Arun Vijo Tharakan: AI/ML Lead

- Alen Thomas John: Data Scientist

- ashwin Prathap: Web Developer

- Anjali Thomas: UI/UX Designer

- Ann Maria Joby: UI/UX Designer

- Aryasree Nambiar: UI/UX Designer