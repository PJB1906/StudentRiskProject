# Student Performance Risk Prediction System

A Streamlit demonstration of how a dashboard could flag students at academic risk. It runs entirely on **synthetic data**; it has not been validated on real students.

![Python](https://img.shields.io/badge/Python-3.12-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.4-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.39-red)
![License](https://img.shields.io/badge/License-MIT-green)


🚀 **[Live Demo](https://studentrisk.streamlit.app/)** ← Click here to try it!
## Table of Contents
- [Overview](#overview)
- [Features](#features)
- [Demo](#demo)
- [Installation](#installation)
- [Usage](#usage)
- [Technology Stack](#technology-stack)
- [Project Structure](#project-structure)
- [Model Performance](#model-performance)
- [Screenshots](#screenshots)
- [Contributing](#contributing)
- [Contact](#contact)

## Overview

The app generates 100,000 synthetic student records, trains a Random Forest on them and
lets you explore the results: risk distribution, per-student prediction, search and export.

**Read the accuracy figure with care.** The "at risk" label is not observed. It is computed
from the model's own inputs: the top 30% of
`0.30·(100 − attendance) + 0.25·(100 − assignment) + 15·(4 − GPA) + 0.20·(100 − internal)`.
The model is therefore relearning a known formula, and its high score says nothing about
how well it would predict real outcomes.

##  Features

###  Dashboard
- Overview of total students, at-risk count, and model accuracy
- Risk distribution visualizations (pie charts, bar graphs)
- Department and subject-wise risk analysis
- Gender-based performance insights
- Feature analysis with box plots

### Risk Prediction
- Individual student risk assessment
- Interactive sliders for data input
- Real-time probability scoring
- Visual risk gauge (0-100 scale)
- Personalized intervention recommendations

### Student Search
- Search by student name or ID
- Filter by risk status (All/At Risk/Safe)
- View complete student profiles
- Export search results to CSV

### Model Performance
- Confusion matrix visualization
- Feature importance analysis
- Detailed classification report
- ROC-AUC score metrics

### Data Export
- Download full dataset (CSV)
- Export at-risk students only
- Export filtered search results

## Demo

![Dashboard Screenshot](screenshots/dashboard.png)
*Main dashboard showing key metrics and visualizations*

![Prediction Screenshot](screenshots/prediction.png)
*Real-time risk prediction interface*

## Installation

### Prerequisites
- Python 3.9 to 3.12 (the pinned packages do not install on newer versions)
- pip package manager

### Step 1: Clone the Repository
```bash
git clone https://github.com/PJB1906/StudentRiskProject.git
cd StudentRiskProject
```

### Step 2: Create Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Run the Application
```bash
streamlit run app.py
```

The application will open automatically in your default browser at `http://localhost:8501`

##  Usage

### Running the Dashboard
1. Start the application using `streamlit run app.py`
2. Wait 10-15 seconds for initial data generation and model training
3. Navigate through different pages using the sidebar

### Making Predictions
1. Go to "Predict Risk" page
2. Enter student information using sliders
3. Click "Predict Risk" button
4. View prediction result and recommendations

### Searching Students
1. Go to "Student Search" page
2. Enter student name or ID
3. Apply risk filter if needed
4. View results and export if required

## 🛠️ Technology Stack

| Category | Technologies |
|----------|-------------|
| **Programming** | Python 3.12 |
| **Machine Learning** | Scikit-learn, Random Forest Classifier |
| **Data Processing** | Pandas, NumPy |
| **Web Framework** | Streamlit |
| **Visualization** | Plotly |
| **UI Design** | Custom CSS, Gradient Themes |

##  Project Structure
```
StudentRiskProject/
│
├── app.py                    # Main application file
├── requirements.txt          # Python dependencies
├── README.md                 # Project documentation
│
├── screenshots/              # Application screenshots
│   ├── dashboard.png
│   ├── prediction.png
│   ├── search.png
│   └── performance.png
│
└── .gitignore               # Git ignore file
```

##  Model Performance

Measured on a held-out 20% of the synthetic data (see the caveat in the overview):

| Metric | Value |
|--------|-------|
| **Accuracy** | 98.0% |
| **ROC-AUC** | 0.999 |
| **Features** | attendance, assignment score, previous GPA, internal marks, semester |

### Feature importance in the trained model

| Feature | Importance |
|---|---|
| Previous GPA | 0.54 |
| Attendance | 0.19 |
| Assignment score | 0.15 |
| Internal marks | 0.12 |
| Semester | 0.00 (random, and not part of the label) |

## Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Risk Prediction
![Prediction](screenshots/prediction.png)

### Student Search
![Search](screenshots/search.png)

### Model Performance
![Performance](screenshots/performance.png)

## Dataset Details

The system uses synthetically generated data with the following characteristics:

- **Total Records:** 100,000 students
- **Demographics:** Diverse Indian names (Hindu, Muslim, Christian, Sikh)
- **Departments:** Engineering, Science, Commerce, Arts
- **Subjects:** 8 different subjects
- **Data Precision:** 2 decimal places for realistic measurements
- **Outliers:** 10% abnormal data for robustness testing

### Sample Data
| Student ID | Name | Attendance % | Assignment Score | GPA | Internal Marks | Status |
|------------|------|--------------|------------------|-----|----------------|--------|
| STU000001 | Aarav Sharma | 78.53 | 72.84 | 3.21 | 68.47 | Safe ✅ |
| STU000002 | Fatima Khan | 23.47 | 27.93 | 1.23 | 29.48 | At Risk ⚠️ |
| STU000003 | Karthik Reddy | 85.17 | 89.62 | 3.68 | 81.29 | Safe ✅ |


## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a new branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -m 'Add some feature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request


## Contact

**Puranjyoti Bera**
- GitHub: https://github.com/PJB1906
- LinkedIn: https://linkedin.com/in/puranjyotibera
- Email: pjb.pkbrb@gmail.com

---

## Acknowledgments

- Dataset inspired by real-world educational data patterns
- UI design influenced by modern web application trends
- Built using Python and Streamlit

