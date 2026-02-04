
import pandas as pd

from modules.data_loader import load_users, load_events

users = load_users("data/lovoo_users.csv")
events = load_events("data/lovoo_events.csv")

print(users.head())
print(events.head())

print("Users shape:", users.shape)
print("Events shape:", events.shape)


# Select useful behavioral/profile features
selected_cols = [
    'userId',
    'age',
    'gender',
    'counts_pictures',
    'whazzup',
    'isSystemProfile'
]

user_features = users[selected_cols].copy()
print(user_features.head())

# Fill missing values
user_features['whazzup'] = user_features['whazzup'].fillna("")
user_features['isSystemProfile'] = user_features['isSystemProfile'].fillna(False)

# Bio length
user_features['bio_length'] = user_features['whazzup'].apply(len)

# Has bio or not
user_features['has_bio'] = user_features['bio_length'].apply(lambda x: 1 if x > 0 else 0)

# Low picture count flag
user_features['low_picture_count'] = user_features['counts_pictures'].apply(
    lambda x: 1 if x <= 2 else 0
)


# Age normalization (optional but clean)
user_features['age_normalized'] = user_features['age'] / user_features['age'].max()


# Profile completeness score
user_features['profile_completeness'] = (
    user_features['has_bio'] +
    (user_features['counts_pictures'] > 0).astype(int)
)



final_features = user_features[
    [
        'userId',
        'age_normalized',
        'counts_pictures',
        'bio_length',
        'has_bio',
        'low_picture_count',
        'profile_completeness'
    ]
].copy()

print(final_features.head())
print(final_features.describe())


# Simple heuristic risk score (pseudo-label)
final_features['risk_score'] = (
    final_features['low_picture_count'] * 0.4 +
    (final_features['has_bio'] == 0).astype(int) * 0.3 +
    (final_features['profile_completeness'] <= 1).astype(int) * 0.3
)

def label_profile(score):
    if score >= 0.7:
        return 1   # fake
    else:
        return 0   # genuine

final_features['label'] = final_features['risk_score'].apply(label_profile)

print(final_features['label'].value_counts())


#prepare features and labels

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score


X = final_features[
    [
        'age_normalized',
        'counts_pictures',
        'bio_length',
        'has_bio',
        'low_picture_count',
        'profile_completeness'
    ]
]

y = final_features['label']


#train test and split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)


#train logestic regression model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


#model evaluation
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))


#save the trained model

import joblib

joblib.dump(model, "lovoo_baseline_model.pkl")
print("Model saved successfully.")


print(events.columns)

# Convert last online timestamp
events['lastOnlineTs'] = pd.to_datetime(events['lastOnlineTs'], unit='ms', errors='coerce')

# Remove missing timestamps
events = events.dropna(subset=['userId', 'lastOnlineTs'])

print(events[['userId', 'lastOnlineTs']].head())



#recency(hours since last online)
from datetime import datetime

current_time = events['lastOnlineTs'].max()

events['hours_since_last_online'] = (
    current_time - events['lastOnlineTs']
).dt.total_seconds() / 3600

print(events[['userId', 'hours_since_last_online']].head())



#online status flag within last 6 hours

events['always_online_flag'] = events['hours_since_last_online'].apply(
    lambda x: 1 if x < 6 else 0
)


#aggregate to user level
temporal_features = events.groupby('userId').agg(
    avg_hours_since_last_online=('hours_since_last_online', 'mean'),
    always_online_ratio=('always_online_flag', 'mean')
).reset_index()

print(temporal_features.head())

#merge with main dataset


final_dataset = final_features.merge(
    temporal_features,
    on='userId',
    how='left'
)

final_dataset[['avg_hours_since_last_online', 'always_online_ratio']] = (
    final_dataset[['avg_hours_since_last_online', 'always_online_ratio']]
    .fillna(final_dataset[['avg_hours_since_last_online', 'always_online_ratio']].mean())
)

print(final_dataset.head())



final_dataset['temporal_risk'] = final_dataset['always_online_ratio'].apply(
    lambda x: 1 if x > 0.8 else 0
)


#final risk score


# Final combined risk score (behavioral + temporal)
final_dataset['final_risk_score'] = (
    0.7 * final_dataset['risk_score'] +
    0.3 * final_dataset['always_online_ratio']
)

#converted into 3 categories
def final_decision(score):
    if score >= 0.75:
        return "Inauthentic"
    elif score >= 0.40:
        return "Potentially Inauthentic"
    else:
        return "Authentic"

final_dataset['final_decision'] = final_dataset['final_risk_score'].apply(final_decision)

#output verification
print(final_dataset[['risk_score', 'always_online_ratio',
                     'final_risk_score', 'final_decision']].head())

print(final_dataset['final_decision'].value_counts())




# -------------------------------
# DEMO 1: Random profile prediction
# -------------------------------

random_profile = final_dataset.sample(1)

print("\n--- RANDOM PROFILE PREDICTION ---")
print(random_profile[[
    'userId',
    'risk_score',
    'always_online_ratio',
    'final_risk_score',
    'final_decision'
]])


# -------------------------------
# DEMO 2: Manually selected profile
# -------------------------------

selected_user_id = "4e3842f79b70e7ea57000064"  # change to any userId you want

selected_profile = final_dataset[
    final_dataset['userId'] == selected_user_id
]

print("\n--- SELECTED PROFILE PREDICTION ---")
print(selected_profile[[
    'userId',
    'risk_score',
    'always_online_ratio',
    'final_risk_score',
    'final_decision'
]])




final_dataset.to_csv("final_dataset.csv", index=False)
print("Final dataset saved for Streamlit demo.")






