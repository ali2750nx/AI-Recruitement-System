import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import random



def generate_training_data(num_samples=500):
    random.seed(42)
    np.random.seed(42)

    data = []
    for _ in range(num_samples):
        skills_count     = random.randint(1, 15)
        experience_years = random.randint(0, 15)
        skill_match      = random.uniform(0, 100)
        has_degree       = random.randint(0, 1)
        num_projects     = random.randint(0, 10)

        success_score = (
            skill_match * 0.4 +
            experience_years * 2 +
            skills_count * 1.5 +
            has_degree * 10 +
            num_projects * 2 +
            random.uniform(-5, 5)
        )
        success_score = max(0, min(100, success_score))

        data.append({
            "skills_count": skills_count,
            "experience_years": experience_years,
            "skill_match": skill_match,
            "has_degree": has_degree,
            "num_projects": num_projects,
            "success_score": success_score,
        })

    return pd.DataFrame(data)



def train_linear_regression(df):
    features = ["skills_count", "experience_years", 
                "skill_match", "has_degree", "num_projects"]
    
    X = df[features]
    y = df["success_score"]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    model = LinearRegression()
    model.fit(X_train, y_train)
    
    score = model.score(X_test, y_test)
    
    return model, round(score * 100, 2)

def predict_success_score(model, candidate):
    features = np.array([[
        candidate["skills_count"],
        candidate["experience_years"],
        candidate["skill_match"],
        candidate["has_degree"],
        candidate["num_projects"],
    ]])
    prediction = model.predict(features)[0]
    return round(max(0, min(100, prediction)), 1)




def train_random_forest(df):
    features = ["skills_count", "experience_years",
                "skill_match", "has_degree", "num_projects"]

    def get_label(score):
        if score >= 70:
            return "Hire"
        elif score >= 45:
            return "Maybe"
        else:
            return "Reject"

    df["label"] = df["success_score"].apply(get_label)

    X = df[features]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    score = model.score(X_test, y_test)

    return model, round(score * 100, 2)

def predict_hiring_decision(model, candidate):
    features = np.array([[
        candidate["skills_count"],
        candidate["experience_years"],
        candidate["skill_match"],
        candidate["has_degree"],
        candidate["num_projects"],
    ]])
    decision = model.predict(features)[0]
    probability = model.predict_proba(features)[0]
    confidence = round(max(probability) * 100, 1)
    return decision, confidence


def train_kmeans(df):
    features = ["skills_count", "experience_years",
                "skill_match", "num_projects"]

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    model.fit(X_scaled)

    return model, scaler

def predict_candidate_cluster(model, scaler, candidate):
    features = np.array([[
        candidate["skills_count"],
        candidate["experience_years"],
        candidate["skill_match"],
        candidate["num_projects"],
    ]])

    features_scaled = scaler.transform(features)
    cluster = model.predict(features_scaled)[0]

    cluster_names = {
        0: ("Junior Profile", "🟡"),
        1: ("Senior Profile", "🟢"),
        2: ("Mid Level Profile", "🔵"),
    }

    name, emoji = cluster_names.get(cluster, ("Unknown", "⚪"))
    return name, emoji

def get_all_predictions(candidate):
    df = generate_training_data()

    lr_model, lr_accuracy  = train_linear_regression(df)
    rf_model, rf_accuracy  = train_random_forest(df)
    km_model, km_scaler    = train_kmeans(df)

    success_score          = predict_success_score(lr_model, candidate)
    decision, confidence   = predict_hiring_decision(rf_model, candidate)
    cluster_name, emoji    = predict_candidate_cluster(km_model, km_scaler, candidate)

    return {
        "success_score": success_score,
        "lr_accuracy": lr_accuracy,
        "decision": decision,
        "confidence": confidence,
        "rf_accuracy": rf_accuracy,
        "cluster": cluster_name,
        "cluster_emoji": emoji,
    }