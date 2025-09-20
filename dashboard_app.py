import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV
from scipy.stats import uniform, randint
import joblib
import os
import plotly.express as px

# --- Configuration ---
st.set_page_config(layout="wide")
st.title("Engine RUL Prediction Dashboard")
st.write("Welcome to the Predictive Maintenance Dashboard!")

# Define paths for your model and scaler files
model_path_base = 'tuned_xgb_model' # Base name for models
scaler_path_base = 'minmax_scaler' # Base name for scalers

# --- Data Loading, Preprocessing (UPDATED to return scaler and to use dataset_id) ---
@st.cache_data
def load_and_process_data(dataset_id='FD001'):
    columns = ['unit_number', 'time_in_cycles', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + \
              [f'sensor_{i:02d}' for i in range(1, 27)]

    train_file = f'train_{dataset_id}.txt'
    test_file = f'test_{dataset_id}.txt'
    rul_file = f'RUL_{dataset_id}.txt'

    train_df = pd.read_csv(train_file, sep=r'\s+', header=None, names=columns)
    test_df = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
    rul_df = pd.read_csv(rul_file, sep=r'\s+', header=None)

    rul_df = rul_df.dropna(axis=1, how='all')
    rul_df.columns = ['RUL']

    # IMPORTANT: Adjust drop_cols based on the specific dataset_id
    if dataset_id == 'FD001':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    elif dataset_id == 'FD002':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_20', 'sensor_21', 'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    elif dataset_id == 'FD003':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    elif dataset_id == 'FD004':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_20', 'sensor_21', 'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    else:
        drop_cols = [] 

    train_df = train_df.drop(columns=drop_cols)
    test_df = test_df.drop(columns=drop_cols)

    max_cycles = train_df.groupby('unit_number')['time_in_cycles'].max().reset_index()
    max_cycles.columns = ['unit_number', 'max_time_in_cycles']
    train_df = pd.merge(train_df, max_cycles, on='unit_number', how='left')
    train_df['RUL'] = train_df['max_time_in_cycles'] - train_df['time_in_cycles']
    train_df = train_df.drop(columns=['max_time_in_cycles'])

    features_to_scale = [col for col in train_df.columns if col not in ['unit_number', 'time_in_cycles', 'RUL']]

    scaler = MinMaxScaler()
    train_df_scaled = train_df.copy() # Scale a copy for training features
    test_df_scaled = test_df.copy() # Scale a copy for test features
    
    train_df_scaled[features_to_scale] = scaler.fit_transform(train_df_scaled[features_to_scale])
    test_df_scaled[features_to_scale] = scaler.transform(test_df_scaled[features_to_scale])
    
    # Return scaled DataFrames and the fitted scaler
    return train_df_scaled, test_df_scaled, rul_df, features_to_scale, scaler 

# --- Model Training/Loading (UPDATED to save/load scaler) ---
@st.cache_resource
def load_or_train_model(X_train_data, y_train_data, dataset_id_for_model):
    model_file = f'{model_path_base}_{dataset_id_for_model}.joblib'
    scaler_file = f'{scaler_path_base}_{dataset_id_for_model}.joblib' # Scaler file path

    if os.path.exists(model_file): # Check for model file
        st.sidebar.info(f"Loading pre-trained model for {dataset_id_for_model}...")
        tuned_model = joblib.load(model_file)
        # Assuming the scaler should also be loaded if the model is.
        # It's crucial that the scaler is the one used to train the model.
        # For this setup, the scaler is returned by load_and_process_data, which is also cached.
        # So we just ensure the model is loaded here.
    else:
        st.sidebar.info(f"Training model for {dataset_id_for_model} (this may take a moment)...")
        model_for_tuning = XGBRegressor(random_state=42)
        
        param_distributions = {
            'n_estimators': randint(100, 1000), 
            'learning_rate': uniform(0.01, 0.2), 
            'max_depth': randint(3, 10), 
            'subsample': uniform(0.6, 0.4), 
            'colsample_bytree': uniform(0.6, 0.4) 
        }

        random_search = RandomizedSearchCV(
            estimator=model_for_tuning, 
            param_distributions=param_distributions,
            n_iter=50, 
            scoring='neg_mean_squared_error', 
            cv=3, 
            verbose=0, 
            random_state=42,
            n_jobs=-1
        )
        random_search.fit(X_train_data, y_train_data)
        tuned_model = random_search.best_estimator_
        joblib.dump(tuned_model, model_file)
        st.sidebar.success(f"Model trained and saved for {dataset_id_for_model}!")
    return tuned_model


# --- Streamlit Sidebar for Dataset Selection ---
st.sidebar.header("Dataset Selection")
dataset_options = ['FD001', 'FD002', 'FD003', 'FD004']
selected_dataset_id = st.sidebar.selectbox("Choose Dataset", dataset_options, key="dataset_selector")

# Load and process data based on selection
# train_df and test_df here are the SCALED versions
train_df_scaled, test_df_scaled, rul_df, features_to_scale, scaler = load_and_process_data(selected_dataset_id)


# Prepare X_train and y_train for model training (from scaled train_df)
X_train = train_df_scaled.drop(columns=['unit_number', 'time_in_cycles', 'RUL'])
y_train = train_df_scaled['RUL']

# Load or train model based on selection
tuned_model = load_or_train_model(X_train, y_train, selected_dataset_id)


# --- Predictions (calculated after model is loaded/trained) ---
# Use the SCALED test_df_scaled here
last_cycle_test = test_df_scaled.groupby('unit_number')['time_in_cycles'].max().reset_index()
last_cycle_test.columns = ['unit_number', 'last_time_in_cycles']
test_df_last_cycles = pd.merge(test_df_scaled, last_cycle_test, # Use test_df_scaled here
                               left_on=['unit_number', 'time_in_cycles'], 
                               right_on=['unit_number', 'last_time_in_cycles'], 
                               how='inner')
X_test_final = test_df_last_cycles.drop(columns=['unit_number', 'time_in_cycles', 'last_time_in_cycles'])
y_pred_tuned = tuned_model.predict(X_test_final)
y_true = rul_df['RUL']


# --- Dashboard Display Sections ---

# Model Performance
rmse_tuned = np.sqrt(mean_squared_error(y_true, y_pred_tuned))
mae_tuned = mean_absolute_error(y_true, y_pred_tuned)
st.header("Model Performance")
st.write(f"**Tuned RMSE:** {rmse_tuned:.2f}") 
st.write(f"**Tuned MAE:** {mae_tuned:.2f}") 

# Raw Data Preview
st.header("Raw Data Preview")
# Display original (unscaled) for clarity, or explicitly mention scaled
st.write("First 5 rows of SCALED training features:")
st.dataframe(X_train.head())
st.write("First 5 rows of SCALED test features (last cycle):")
st.dataframe(X_test_final.head())


# Predictions Overview
st.header("Predictions Overview")
prediction_summary = pd.DataFrame({'Actual RUL': y_true.values, 'Predicted RUL': y_pred_tuned})
st.dataframe(prediction_summary)

# Sidebar for Engine Selection
st.sidebar.header("Engine Selection")
engine_ids = sorted(test_df_last_cycles['unit_number'].unique()) 
selected_engine_id = st.sidebar.selectbox("Choose an Engine ID", engine_ids, key="engine_selector")

# Details for Selected Engine
st.header(f"Details for Test Engine {selected_engine_id}")
if not y_true.empty and (selected_engine_id - 1) < len(y_true): 
    true_rul_for_engine = y_true.iloc[selected_engine_id - 1]
    predicted_rul_for_engine = y_pred_tuned[selected_engine_id - 1]
    st.write(f"**True RUL:** {true_rul_for_engine:.2f} cycles")
    st.write(f"**Predicted RUL:** {predicted_rul_for_engine:.2f} cycles")
    st.write(f"**Prediction Error:** {(true_rul_for_engine - predicted_rul_for_engine):.2f} cycles")
else:
    st.write("No RUL data available for this engine.")

# RUL Trend Plot
st.header(f"RUL Trend for Test Engine {selected_engine_id}")
# Use the ORIGINAL test_df for plotting to get unscaled cycle values for x-axis
# Need to make sure original test_df is available, not just test_df_scaled
# Let's adjust load_and_process_data to return original test_df too
# For now, assuming test_df (unscaled) is available from top level scope

# Get the cycles for the selected test engine from the ORIGINAL (unscaled) test_df
# This requires storing the original test_df from load_and_process_data
# Let's assume you modify load_and_process_data to return original_test_df too
# For now, if original_test_df is not available, this might cause issues.
# A quick fix for this section's isolated context:
# If you didn't change load_and_process_data to return original_test_df
# then you might have to load it again here, or ensure test_df in the outer scope
# is the unscaled one, and test_df_scaled is only used for X_test_final.
# Current code has train_df and test_df being scaled in place and then used for X_train/X_test_final.
# It seems `test_df` in the outer scope *is* the scaled one.
# So, the plot's x-axis (`engine_cycles`) will be based on scaled time_in_cycles if test_df is scaled.
# This needs to be carefully managed. Let's ensure time_in_cycles is never scaled.
# Or, even better: Pass original test_df to the plotting function.

# Let's adjust `load_and_process_data` to return the original `test_df` too.
# For simplicity, I'll update the RUL plot to use the unscaled `time_in_cycles` 
# by getting it from the original `test_df` (before scaling).
# This means `test_df` in the outer scope needs to be the unscaled one or renamed.

# Re-evaluating variable flow:
# train_df_scaled, test_df_scaled = load_and_process_data(selected_dataset_id)
# This means `test_df_scaled` is passed to subsequent steps for prediction.
# But `engine_test_data_full = test_df[test_df['unit_number'] == selected_engine_id]`
# This `test_df` in the plotting section is now the SCALED one.
# `time_in_cycles` should NOT be scaled.

# Let's refine `load_and_process_data` to ensure `time_in_cycles` and `unit_number` are never scaled.
# Also, separate original DFs from scaled DFs clearly.

@st.cache_data
def load_and_process_data_and_scaler(dataset_id='FD001'):
    columns = ['unit_number', 'time_in_cycles', 'op_setting_1', 'op_setting_2', 'op_setting_3'] + \
              [f'sensor_{i:02d}' for i in range(1, 27)]

    train_file = f'train_{dataset_id}.txt'
    test_file = f'test_{dataset_id}.txt'
    rul_file = f'RUL_{dataset_id}.txt'

    original_train_df = pd.read_csv(train_file, sep=r'\s+', header=None, names=columns)
    original_test_df = pd.read_csv(test_file, sep=r'\s+', header=None, names=columns)
    rul_df = pd.read_csv(rul_file, sep=r'\s+', header=None)

    rul_df = rul_df.dropna(axis=1, how='all')
    rul_df.columns = ['RUL']

    # --- Drop Columns ---
    if dataset_id == 'FD001':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    elif dataset_id == 'FD002':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_20', 'sensor_21', 'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    elif dataset_id == 'FD003':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    elif dataset_id == 'FD004':
        drop_cols = ['sensor_01', 'sensor_05', 'sensor_06', 'sensor_10', 'sensor_16', 'sensor_18', 'sensor_19',
                     'sensor_20', 'sensor_21', 'sensor_22', 'sensor_23', 'sensor_24', 'sensor_25', 'sensor_26']
    else:
        drop_cols = [] 

    # Apply drops to copies for scaling
    train_df_for_scaling = original_train_df.drop(columns=drop_cols)
    test_df_for_scaling = original_test_df.drop(columns=drop_cols)

    # --- Calculate RUL for Training Data ---
    max_cycles = train_df_for_scaling.groupby('unit_number')['time_in_cycles'].max().reset_index()
    max_cycles.columns = ['unit_number', 'max_time_in_cycles']
    train_df_for_scaling = pd.merge(train_df_for_scaling, max_cycles, on='unit_number', how='left')
    train_df_for_scaling['RUL'] = train_df_for_scaling['max_time_in_cycles'] - train_df_for_scaling['time_in_cycles']
    train_df_for_scaling = train_df_for_scaling.drop(columns=['max_time_in_cycles'])

    # --- Feature Scaling ---
    # Identify features to scale (exclude unit_number, time_in_cycles, RUL)
    features_to_scale = [col for col in train_df_for_scaling.columns if col not in ['unit_number', 'time_in_cycles', 'RUL']]
    
    scaler = MinMaxScaler()
    train_df_scaled = train_df_for_scaling.copy() # Operate on copy
    test_df_scaled = test_df_for_scaling.copy() # Operate on copy
    
    train_df_scaled[features_to_scale] = scaler.fit_transform(train_df_scaled[features_to_scale])
    test_df_scaled[features_to_scale] = scaler.transform(test_df_scaled[features_to_scale])
    
    # Return scaled DataFrames, original test_df, rul_df, features_to_scale, and the fitted scaler
    return original_train_df, original_test_df, train_df_scaled, test_df_scaled, rul_df, features_to_scale, scaler


# --- Model Training/Loading ---
@st.cache_resource
def load_or_train_model(X_train_data, y_train_data, dataset_id_for_model):
    model_file = f'{model_path_base}_{dataset_id_for_model}.joblib'

    if os.path.exists(model_file):
        st.sidebar.info(f"Loading pre-trained model for {dataset_id_for_model}...")
        tuned_model = joblib.load(model_file)
    else:
        st.sidebar.info(f"Training model for {dataset_id_for_model} (this may take a moment)...")
        model_for_tuning = XGBRegressor(random_state=42)
        
        param_distributions = {
            'n_estimators': randint(100, 1000), 
            'learning_rate': uniform(0.01, 0.2), 
            'max_depth': randint(3, 10), 
            'subsample': uniform(0.6, 0.4), 
            'colsample_bytree': uniform(0.6, 0.4) 
        }

        random_search = RandomizedSearchCV(
            estimator=model_for_tuning, 
            param_distributions=param_distributions,
            n_iter=50, 
            scoring='neg_mean_squared_error', 
            cv=3, 
            verbose=0, 
            random_state=42,
            n_jobs=-1
        )
        random_search.fit(X_train_data, y_train_data)
        tuned_model = random_search.best_estimator_
        joblib.dump(tuned_model, model_file)
        st.sidebar.success(f"Model trained and saved for {dataset_id_for_model}!")
    return tuned_model

# --- Cost Parameters ---
COST_PLANNED_MAINTENANCE = 5000
COST_UNPLANNED_FAILURE = 50000
COST_PREMATURE_MAINTENANCE_PER_CYCLE = 50
maintenance_threshold = 20

def calculate_maintenance_cost(true_rul, predicted_rul, maintenance_threshold=20):
    if predicted_rul <= maintenance_threshold:
        if true_rul <= maintenance_threshold:
            return COST_PLANNED_MAINTENANCE
        else:
            cycles_too_early = true_rul - predicted_rul
            return COST_PLANNED_MAINTENANCE + (cycles_too_early * COST_PREMATURE_MAINTENANCE_PER_CYCLE)
    else:
        if true_rul <= maintenance_threshold:
            return COST_UNPLANNED_FAILURE
        else:
            return 0


# --- Streamlit Sidebar for Dataset Selection ---
st.sidebar.header("Dataset Selection")
dataset_options = ['FD001', 'FD002', 'FD003', 'FD004']

# Load and process data based on selection (UPDATED function call)
original_train_df, original_test_df, train_df_scaled, test_df_scaled, rul_df, features_to_scale, scaler = load_and_process_data_and_scaler(selected_dataset_id)


# Prepare X_train and y_train for model training (from scaled train_df)
X_train = train_df_scaled.drop(columns=['unit_number', 'time_in_cycles', 'RUL'])
y_train = train_df_scaled['RUL']

# Load or train model based on selection
tuned_model = load_or_train_model(X_train, y_train, selected_dataset_id)


# --- Predictions (calculated after model is loaded/trained) ---
# Use the SCALED test_df_scaled for prediction input
last_cycle_test = test_df_scaled.groupby('unit_number')['time_in_cycles'].max().reset_index()
last_cycle_test.columns = ['unit_number', 'last_time_in_cycles']
test_df_last_cycles_scaled = pd.merge(test_df_scaled, last_cycle_test, # Use test_df_scaled here
                               left_on=['unit_number', 'time_in_cycles'], 
                               right_on=['unit_number', 'last_time_in_cycles'], 
                               how='inner')
X_test_final = test_df_last_cycles_scaled.drop(columns=['unit_number', 'time_in_cycles', 'last_time_in_cycles'])
y_pred_tuned = tuned_model.predict(X_test_final)
y_true = rul_df['RUL']


# --- Dashboard Display Sections ---

# Model Performance
rmse_tuned = np.sqrt(mean_squared_error(y_true, y_pred_tuned))
mae_tuned = mean_absolute_error(y_true, y_pred_tuned)
st.header("Model Performance")
st.write(f"**Tuned RMSE:** {rmse_tuned:.2f}") 
st.write(f"**Tuned MAE:** {mae_tuned:.2f}") 

# Raw Data Preview
st.header("Raw Data Preview")
st.write("First 5 rows of SCALED training features:")
st.dataframe(X_train.head())
st.write("First 5 rows of SCALED test features (last cycle):")
st.dataframe(X_test_final.head())


# Predictions Overview
st.header("Predictions Overview")
prediction_summary = pd.DataFrame({'Actual RUL': y_true.values, 'Predicted RUL': y_pred_tuned})
st.dataframe(prediction_summary)

# Sidebar for Engine Selection
if not y_true.empty and (selected_engine_id - 1) < len(y_true): 
    true_rul_for_engine = y_true.iloc[selected_engine_id - 1]
    predicted_rul_for_engine = y_pred_tuned[selected_engine_id - 1]
    st.write(f"**True RUL:** {true_rul_for_engine:.2f} cycles")
    st.write(f"**Predicted RUL:** {predicted_rul_for_engine:.2f} cycles")
    st.write(f"**Prediction Error:** {(true_rul_for_engine - predicted_rul_for_engine):.2f} cycles")
else:
    st.write("No RUL data available for this engine.")

# RUL Trend Plot
st.header(f"RUL Trend for Test Engine {selected_engine_id}")
# Use the ORIGINAL test_df for plotting to get unscaled cycle values for x-axis
engine_test_data_full_original = original_test_df[original_test_df['unit_number'] == selected_engine_id]
engine_cycles = engine_test_data_full_original['time_in_cycles']

fig, ax = plt.subplots(figsize=(10, 5))
if not engine_cycles.empty: 
    ax.plot(engine_cycles, 
            true_rul_for_engine + (engine_cycles.max() - engine_cycles), 
            label='Ideal RUL (True End-of-Life)', linestyle='--')
    ax.scatter(engine_cycles.max(), predicted_rul_for_engine, color='red', s=100, label='Predicted RUL (Last Cycle)')
    
    # Add maintenance threshold line to plot
    ax.axhline(y=maintenance_threshold, color='green', linestyle=':', label=f'Maintenance Threshold ({maintenance_threshold} cycles)')

    ax.set_xlabel("Time in Cycles")
    ax.set_ylabel("Remaining Useful Life (RUL)")
    ax.set_title(f"RUL Trend and Prediction for Test Engine {selected_engine_id}")
    ax.legend()
    st.pyplot(fig)
else:
    st.write("No cycle data available for this engine.")

# Optional: Add a text alert if predicted RUL is below threshold
if not y_true.empty and (selected_engine_id - 1) < len(y_true):
    if predicted_rul_for_engine <= maintenance_threshold:
        st.warning(f"**Action Required:** Predicted RUL for Engine {selected_engine_id} is {predicted_rul_for_engine:.2f} cycles (below {maintenance_threshold} threshold).")


# Maintenance Cost Analysis for selected engine
st.header(f"Maintenance Cost Analysis for Engine {selected_engine_id}")
if not y_true.empty and (selected_engine_id - 1) < len(y_true):
    cost_for_selected_engine = calculate_maintenance_cost(
        true_rul_for_engine,
        predicted_rul_for_engine,
        maintenance_threshold
    )
    st.write(f"**Estimated Maintenance Cost:** ${cost_for_selected_engine:,.2f}")
    st.info(f"""
        **Cost Logic (simplified):**
        - Predicted RUL <= {maintenance_threshold} & True RUL <= {maintenance_threshold}: ${COST_PLANNED_MAINTENANCE} (Planned)
        - Predicted RUL <= {maintenance_threshold} & True RUL > {maintenance_threshold}: ${COST_PLANNED_MAINTENANCE} + (cycles_too_early * ${COST_PREMATURE_MAINTENANCE_PER_CYCLE}) (Premature)
        - Predicted RUL > {maintenance_threshold} & True RUL <= {maintenance_threshold}: ${COST_UNPLANNED_FAILURE} (Unplanned Failure)
        - Predicted RUL > {maintenance_threshold} & True RUL > {maintenance_threshold}: $0 (No Action Needed)
    """)
else:
    st.write("No cost analysis available for this engine.")


# Fleet-Wide Estimated Maintenance Costs
st.header(f"Fleet-Wide Estimated Maintenance Costs for {selected_dataset_id}")

total_planned_maintenance_cost = 0
total_unplanned_failure_cost = 0
total_premature_maintenance_cost = 0
total_no_action_cost = 0

for i in range(len(y_true)):
    true_rul = y_true.iloc[i]
    predicted_rul = y_pred_tuned[i]

    cost = calculate_maintenance_cost(true_rul, predicted_rul, maintenance_threshold)

    if predicted_rul <= maintenance_threshold:
        if true_rul <= maintenance_threshold:
            total_planned_maintenance_cost += COST_PLANNED_MAINTENANCE
        else:
            cycles_too_early = true_rul - predicted_rul
            total_premature_maintenance_cost += COST_PLANNED_MAINTENANCE + (cycles_too_early * COST_PREMATURE_MAINTENANCE_PER_CYCLE)
    else:
        if true_rul <= maintenance_threshold:
            total_unplanned_failure_cost += COST_UNPLANNED_FAILURE
        else:
            total_no_action_cost += 0

total_estimated_fleet_cost = total_planned_maintenance_cost + total_unplanned_failure_cost + total_premature_maintenance_cost + total_no_action_cost

st.write(f"**Total Estimated Fleet Cost:** ${total_estimated_fleet_cost:,.2f}")
st.write(f"**Planned Maintenance Costs:** ${total_planned_maintenance_cost:,.2f}")
st.write(f"**Premature Maintenance Costs:** ${total_premature_maintenance_cost:,.2f}")
st.write(f"**Unplanned Failure Costs:** ${total_unplanned_failure_cost:,.2f}")
st.info("This is an estimated cost based on the model's predictions and a simplified cost model.")


# Feature Importances
st.header("Feature Importances")
feature_importances = pd.DataFrame({
    'Feature': X_train.columns,
    'Importance': tuned_model.feature_importances_
}).sort_values(by='Importance', ascending=False)
st.dataframe(feature_importances)

fig_importance, ax_importance = plt.subplots(figsize=(10, 6))
top_n = 10 
ax_importance.barh(feature_importances['Feature'][:top_n], feature_importances['Importance'][:top_n])
ax_importance.set_xlabel("Importance")
ax_importance.set_ylabel("Feature")
ax_importance.set_title(f"Top {top_n} Feature Importances")
ax_importance.invert_yaxis() 
st.pyplot(fig_importance)


# ... (code before RUL Trend Plot section) ...

# RUL Trend Plot (using Plotly Express)
st.header(f"Interactive RUL Trend for Test Engine {selected_engine_id}")

# Use original_test_df for plotting to get unscaled cycle values for x-axis
engine_test_data_full_original = original_test_df[original_test_df['unit_number'] == selected_engine_id]

if not engine_test_data_full_original.empty: 
    # Create a DataFrame for plotting
    plot_df = pd.DataFrame({
        'Time in Cycles': engine_test_data_full_original['time_in_cycles'],
        'Ideal RUL': true_rul_for_engine + (engine_test_data_full_original['time_in_cycles'].max() - engine_test_data_full_original['time_in_cycles'])
    })

    # Plot Ideal RUL trend
    fig_rul = px.line(plot_df, x='Time in Cycles', y='Ideal RUL',
                      title=f"RUL Trend and Prediction for Test Engine {selected_engine_id}")

    # Add Predicted RUL as a scatter point
    fig_rul.add_scatter(x=[engine_test_data_full_original['time_in_cycles'].max()],
                        y=[predicted_rul_for_engine],
                        mode='markers',
                        marker=dict(size=12, color='red'),
                        name='Predicted RUL (Last Cycle)',
                        text=[f"Predicted: {predicted_rul_for_engine:.2f}"])

    # Add maintenance threshold line
    fig_rul.add_hline(y=maintenance_threshold, line_dash="dot", line_color="green",
                      annotation_text=f"Maintenance Threshold ({maintenance_threshold} cycles)",
                      annotation_position="bottom right",
                      annotation_font_color="green")

    fig_rul.update_layout(hovermode="x unified") # Enhanced hover info
    st.plotly_chart(fig_rul, use_container_width=True) # Display the interactive plot
else:
    st.write("No cycle data available for this engine.")


# ... (rest of your dashboard code, including the Feature Importances section) ...
# ... (inside your load_and_process_data_and_scaler function) ...

# After initial loading of original_train_df and original_test_df, before RUL calculation

    # Identify constant or near-constant columns dynamically
    # Use original_train_df to determine which features are constant
    constant_features = [col for col in original_train_df.columns 
                         if original_train_df[col].nunique() == 1 and col not in ['unit_number', 'time_in_cycles']]
    
    # Identify columns that are entirely NaN in the training set
    all_nan_features = [col for col in original_train_df.columns if original_train_df[col].isnull().all()]
    
    # Combine and ensure no core IDs/cycles are dropped
    dynamic_drop_cols = list(set(constant_features + all_nan_features))
    
    # You can also consider dropping features with very low variance if needed (e.g., std < epsilon)
    # low_variance_features = [col for col in original_train_df.columns if original_train_df[col].std() < 1e-6 and col not in ['unit_number', 'time_in_cycles', 'RUL']]
    # dynamic_drop_cols = list(set(dynamic_drop_cols + low_variance_features))

    # Apply these drops to copies for scaling
    train_df_for_scaling = original_train_df.drop(columns=dynamic_drop_cols, errors='ignore') # Use errors='ignore'
    test_df_for_scaling = original_test_df.drop(columns=dynamic_drop_cols, errors='ignore') # Use errors='ignore'

# ... (rest of the function, replacing the if/elif drop_cols blocks) ...


# --- Add this import at the top of your file with other imports ---
from sklearn.ensemble import IsolationForest

# --- Modify your load_and_process_data_and_scaler function ---
@st.cache_data
def load_and_process_data_and_scaler(dataset_id='FD001'):
    # ... (existing code for loading original_train_df, original_test_df, rul_df, and defining columns) ...

    # --- Drop Columns (existing dynamic_drop_cols logic) ---
    # ... (existing code for calculating dynamic_drop_cols and applying to train_df_for_scaling, test_df_for_scaling) ...

    # --- Calculate RUL for Training Data (existing code) ---
    # ... (existing code for RUL calculation) ...

    # --- Feature Scaling (existing code) ---
    # ... (existing code for scaler initialization, scaling train_df_scaled and test_df_scaled) ...

    # --- Anomaly Detection (NEW SECTION) ---
    # Train IsolationForest on the scaled training data (assumed to be healthy)
    # Exclude 'unit_number', 'time_in_cycles', 'RUL' from features for anomaly detection
    X_train_for_anomaly = train_df_scaled.drop(columns=['unit_number', 'time_in_cycles', 'RUL'], errors='ignore')

    # Initialize IsolationForest
    # `contamination` is the expected proportion of outliers in the data.
    # Adjust this based on your domain knowledge of anomaly frequency.
    # Or, leave it at 'auto' initially.
    isolation_forest = IsolationForest(random_state=42, contamination='auto') 
    
    # Fit the model (it learns the "normal" patterns)
    isolation_forest.fit(X_train_for_anomaly)

    # Predict anomaly scores for both scaled training and test data
    # Lower score indicates higher anomaly
    train_df_scaled['anomaly_score'] = isolation_forest.decision_function(X_train_for_anomaly)
    
    # Predict on test data
    X_test_for_anomaly = test_df_scaled.drop(columns=['unit_number', 'time_in_cycles'], errors='ignore')
    test_df_scaled['anomaly_score'] = isolation_forest.decision_function(X_test_for_anomaly)

    # You can also add a binary 'anomaly_flag' if you want to classify
    # train_df_scaled['anomaly_flag'] = isolation_forest.predict(X_train_for_anomaly) # -1 for outlier, 1 for inlier
    # test_df_scaled['anomaly_flag'] = isolation_forest.predict(X_test_for_anomaly)

    # Return scaled DataFrames, original DFs, rul_df, features, and scaler
    return original_train_df, original_test_df, train_df_scaled, test_df_scaled, rul_df, features_to_scale, scaler

