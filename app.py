import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional, GRU
import rnn_model
import stocks
import os

# Ensure weights directory exists
if not os.path.exists('weights'):
    os.makedirs('weights')

st.set_page_config(page_title="Stock Prediction App", layout="wide")

st.title("📈 Stock Price Prediction with LSTM/GRU")

# Sidebar for settings
st.sidebar.header("Configuration")

# Data Source Selection
data_source = st.sidebar.radio("Data Source", ["Yahoo Finance (Auto)", "Upload CSV"])

ticker = "BBCA.JK"
df = None

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None

if data_source == "Yahoo Finance (Auto)":
    ticker = st.sidebar.text_input("Ticker Symbol", value="BBCA.JK")
    start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2015-01-01"))
    end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("today"))
    
    if st.sidebar.button("Fetch Data"):
        with st.spinner(f"Fetching data for {ticker}..."):
            try:
                data = yf.download(ticker, start=start_date, end=end_date)
                if data.empty:
                    st.error("No data found. Please check the ticker symbol.")
                else:
                    st.success(f"Loaded {len(data)} rows for {ticker}")
                    data.reset_index(inplace=True) # Make Date a column
                    st.session_state.df = data
            except Exception as e:
                st.error(f"Error fetching data: {e}")

elif data_source == "Upload CSV":
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file is not None:
        try:
            data = pd.read_csv(uploaded_file, delimiter=";") # Assuming ; delimiter based on stocks.py
            st.session_state.df = data
            st.success("File uploaded successfully!")
        except Exception as e:
            st.error(f"Error reading CSV: {e}")

# Main Content
df = st.session_state.df
if df is not None:
    st.subheader("Raw Data")
    st.dataframe(df.tail())

    # Data Preprocessing
    st.subheader("Data Preprocessing")
    
    # Split Data
    split_ratio = st.sidebar.slider("Train/Test Split Ratio", 0.5, 0.9, 0.8)
    train_size = int(len(df) * split_ratio)
    
    train_df = df.iloc[:train_size].copy()
    test_df = df.iloc[train_size:].copy()
    
    st.write(f"Training samples: {len(train_df)}, Testing samples: {len(test_df)}")

    # Preprocess using stocks.py logic
    # Note: stocks.preprocess modifies in-place and expects 'Adj Close' and 'Date' to exist and be deletable.
    # We need to ensure columns match what stocks.py expects.
    
    # Check required columns
    required_cols = ['Date', 'Adj Close']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        # If 'Adj Close' is missing but 'Close' exists, use 'Close' as 'Adj Close' for compatibility or just skip deletion if not present
        if 'Adj Close' not in df.columns and 'Close' in df.columns:
            train_df['Adj Close'] = train_df['Close']
            test_df['Adj Close'] = test_df['Close']
            st.info("Note: Using 'Close' price instead of 'Adj Close' for analysis.")
        else:
             st.warning(f"Missing columns for default preprocessing: {missing_cols}. Trying to adapt...")
    
    scaling_method = st.sidebar.selectbox("Scaling Method", ['MinMax', 'RobustScaler', 'Standard'], index=0)
    
    # Apply preprocessing
    try:
        # We work on copies to avoid issues if we re-run
        train_processed = stocks.preprocess(train_df.copy(), scaling_method)
        test_processed = stocks.preprocess(test_df.copy(), scaling_method)
        
        st.write("Data processed and scaled.")
        
        # Construct Time Frames
        frame_size = st.sidebar.number_input("Frame Size (Window)", min_value=10, max_value=100, value=64)
        
        x_train, y_train = stocks.construct_time_frames(train_processed, frame_size)
        x_test, y_test = stocks.construct_time_frames(test_processed, frame_size)
        
        st.write(f"x_train shape: {x_train.shape}, y_train shape: {y_train.shape}")
        
        # Model Configuration
        st.subheader("Model Training")
        
        epochs = st.sidebar.number_input("Epochs", min_value=1, max_value=200, value=10)
        batch_size = st.sidebar.number_input("Batch Size", value=32)
        
        if st.button("Train Model"):
            input_shape = x_train.shape[1:]
            
            # Define layers (Simplified version of what's in the notebook)
            layers = [
                LSTM(units=64, return_sequences=True),
                tf.keras.layers.GroupNormalization(),
                Dropout(0.2),
                LSTM(units=64, return_sequences=True),
                tf.keras.layers.GroupNormalization(),
                Dropout(0.2),
                LSTM(units=64),
                tf.keras.layers.GroupNormalization(),
                Dropout(0.2),
                Dense(units=1)
            ]
            
            model_name = f"lstm_{ticker}"
            
            with st.spinner("Training model... This may take a while."):
                model = rnn_model.build_model(input_shape, layers, show_summary=False)
                
                # Capture summary for display
                stringlist = []
                model.summary(print_fn=lambda x: stringlist.append(x))
                short_model_summary = "\n".join(stringlist)
                st.text(short_model_summary)
                
                # Train
                model, history = rnn_model.train(model, model_name, x_train, y_train, epochs=epochs, batch_size=batch_size)
                
                st.success("Training Complete!")
                
                # Plot Loss
                st.subheader("Training Loss")
                fig_loss, ax_loss = plt.subplots(figsize=(10, 4))
                ax_loss.plot(history.history['loss'], label='Loss')
                ax_loss.set_title('Model Loss')
                ax_loss.set_xlabel('Epoch')
                ax_loss.set_ylabel('Loss')
                ax_loss.legend()
                st.pyplot(fig_loss)
                
                # Predictions
                st.subheader("Predictions")
                y_predict = model.predict(x_test)
                
                # Plot Predictions
                fig_pred, ax_pred = plt.subplots(figsize=(10, 4))
                ax_pred.plot(y_test, color='red', label='Real Stock Price')
                ax_pred.plot(y_predict, color='blue', label='Predicted Stock Price')
                ax_pred.set_title(f'{ticker} Price Prediction')
                ax_pred.set_xlabel('Time')
                ax_pred.set_ylabel('Stock Price (Scaled)')
                ax_pred.legend()
                st.pyplot(fig_pred)
                
                # Future Prediction (Next 30 days logic from notebook)
                st.subheader("Future Forecast (Next 30 Steps)")
                results = []
                n_data = x_test.shape[0]
                # Take the last frame
                curr_frame = x_test[n_data-1] 
                
                # We need to feed it back iteratively. 
                # Note: The notebook logic was slightly different, taking data from x_test.
                # Here is a simple iterative prediction:
                
                curr_input = curr_frame.reshape(1, frame_size, x_test.shape[2])
                
                future_predictions = []
                for i in range(30):
                    pred = model.predict(curr_input)[0][0]
                    future_predictions.append(pred)
                    
                    # Update input: remove first element, add new prediction
                    # We need to construct the next input vector. 
                    # Since our input has multiple features (Open, High, Low, Close, Vol), 
                    # but we only predict one (Open?), we can't fully reconstruct the next input 
                    # unless we predict all features or assume they stay same/similar.
                    # The notebook logic:
                    # x = model.predict(data[i:frame_size+i])
                    # This implies 'data' was a long sequence available.
                    # For true future prediction without future data, we can only predict if we have a univariate series 
                    # or a way to predict other features.
                    
                    # Simplified: Just show the test predictions for now as "Future" is complex with multivariate data.
                    pass
                
                st.info("Iterative future prediction requires predicting all features (Open, High, Low, etc.) or using a univariate model. Displaying Test set predictions above.")

    except Exception as e:
        st.error(f"An error occurred during processing: {e}")
        st.write("Debug Info:")
        st.write(df.columns)

else:
    st.info("Please select a data source and fetch/upload data.")
