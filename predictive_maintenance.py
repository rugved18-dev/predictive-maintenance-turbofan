import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
import numpy as np

columns = ['unit_number', 'time_in_cycles', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + \
          [f'sensor_{i:02d}' for i in range(1, 27)]

train_df = pd.read_csv('train_FD001.txt', sep=r'\s+', header=None, names=columns)
test_df = pd.read_csv('test_FD001.txt', sep=r'\s+', header=None, names=columns)
rul_df = pd.read_csv('RUL_FD001.txt', sep=r'\s+', header=None)

rul_df = rul_df.dropna(axis=1, how='all')
rul_df.columns = ['RUL']

drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
             'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']

train_df = train_df.drop(columns=drop_cols)
test_df = test_df.drop(columns=drop_cols)

max_cycles = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
max_cycles.columns = ['unit_number', 'max_time_in_cycles']
train_df = pd.merge(train_df, max_cycles, on='unit_number', how='left')
train_df['RUL'] = train_df['max_time_in_cycles'] - train_df['time_in_cycles']
train_df = train_df.drop(columns=['max_time_in_cycles'])

features_to_scale = [col for col in train_df.columns if col not in ['unit_number', 'time_in_cycles', 'RUL']]
scaler = MinMaxScaler()
train_df[features_to_scale] = scaler.fit_transform(train_df[features_to_scale])
test_df[features_to_scale] = scaler.transform(test_df[features_to_scale])

X_train = train_df.drop(columns=['unit_number', 'time_in_cycles', 'RUL'])
y_train = train_df['RUL']
X_test = test_df.drop(columns=['unit_number', 'time_in_cycles'])

model = XGBRegressor(random_state=42)
model.fit(X_train, y_train)

last_cycle_test = test_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
last_cycle_test.columns = ['unit_number', 'last_time_in_cycles']
test_df_last_cycles = pd.merge(test_df, last_cycle_test,
                               left_on=['unit_number', 'time_in_cycles'],
                               right_on=['unit_number', 'last_time_in_cycles'],
                               how='inner')

X_test_final = test_df_last_cycles.drop(columns=['unit_number', 'time_in_cycles', 'last_time_in_cycles'])
y_pred = model.predict(X_test_final)
y_true = rul_df['RUL']

rmse = np.sqrt(mean_squared_error(y_true, y_pred))
mae = mean_absolute_error(y_true, y_pred)

print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
print(f"Mean Absolute Error (MAE): {mae:.2f}")
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint # For defining distributions

# Define parameter distributions to search
param_distributions = {
    'n_estimators': randint(100, 1000), # Number of boosting rounds
    'learning_rate': uniform(0.01, 0.2), # Step size shrinkage
    'max_depth': randint(3, 10), # Maximum depth of a tree
    'subsample': uniform(0.6, 0.4), # Subsample ratio of the training instance
    'colsample_bytree': uniform(0.6, 0.4) # Subsample ratio of columns when constructing each tree
}

# Initialize RandomizedSearchCV
# 'model' is your XGBRegressor from before
random_search = RandomizedSearchCV(
    estimator=model,
    param_distributions=param_distributions,
    n_iter=50, # Number of parameter settings that are sampled (adjust based on time/resources)
    scoring='neg_mean_squared_error', # Metric to optimize (lower is better, hence neg)
    cv=3, # Number of cross-validation folds
    verbose=1, # Prints progress
    random_state=42,
    n_jobs=-1 # Use all available CPU cores
)

# Fit to the training data
random_search.fit(X_train, y_train)

print("\nBest parameters found: ", random_search.best_params_)
print("Best RMSE (from cross-validation): ", np.sqrt(-random_search.best_score_))

# You can then use random_search.best_estimator_ for final predictions
tuned_model = random_search.best_estimator_



# Use the best model found by RandomizedSearchCV
tuned_model = random_search.best_estimator_

# Make predictions with the tuned model
y_pred_tuned = tuned_model.predict(X_test_final)

# Evaluate the tuned model's performance
rmse_tuned = np.sqrt(mean_squared_error(y_true, y_pred_tuned))
mae_tuned = mean_absolute_error(y_true, y_pred_tuned)

print(f"\n--- Tuned Model Performance ---")
print(f"Tuned Root Mean Squared Error (RMSE): {rmse_tuned:.2f}")
print(f"Tuned Mean Absolute Error (MAE): {mae_tuned:.2f}")




