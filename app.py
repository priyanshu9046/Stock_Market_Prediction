# import pandas as pd
# import yfinance as yf
# import streamlit as st
# import matplotlib.pyplot as plt
# import tensorflow as tf
# from datetime import date


# model = tf.keras.models.load_model('my_model.h5')

# st.set_page_config(page_title="Stock Price Prediction", layout="wide")

# START = "2010-01-01"
# TODAY = date.today().strftime("%Y-%m-%d")

# # Title
# st.title('Stock Price Prediction for TCS')

# # Sidebar for user input
# ticker = st.sidebar.text_input("Enter Ticker Symbol", 'TCS.NS')
# start_date = st.sidebar.date_input("Start Date", pd.to_datetime(START))
# end_date = st.sidebar.date_input("End Date", pd.to_datetime(TODAY))

# # Load data function
# def load_data(ticker, start, end):
#     data = yf.download(ticker, start=start, end=end)
#     data.reset_index(inplace=True)
#     return data

# # Fetch stock data
# data = load_data(ticker, start_date, end_date)
# st.write(f"Displaying stock data for {ticker}")
# st.write(data.head())

# # Plot stock price
# st.subheader("Stock Price Over Time")
# plt.figure(figsize=(12, 6))
# plt.plot(data['Date'], data['Close'], label="Closing Price")
# plt.title(f"{ticker} Stock Price")
# plt.xlabel("Date")
# plt.ylabel("Price (INR)")
# plt.grid(True)
# plt.legend()
# st.pyplot(plt)

# # Sidebar for prediction date
# prediction_date = st.sidebar.date_input("Select Date for Prediction", pd.to_datetime(TODAY))

# # Check if the prediction date exists in the dataset
# if prediction_date in data['Date'].values:
#     # Extracting features for prediction for the selected date
#     x_pred = data[data['Date'] == prediction_date][['Open', 'High', 'Low', 'Volume']]

#     # Model Prediction
#     prediction = model.predict(x_pred)  # Predicting based on the selected date

#     # Display the prediction
#     st.subheader("Predicted Stock Price")
#     st.write(f"Predicted Closing Price for {ticker} on {prediction_date}: INR {prediction[0][0]:.2f}")
# else:
#     st.write("Selected date is not available in the data. Please select a valid date from the available data.")


# import numpy as np
# import pandas as pd
# import yfinance as yf
# from keras.models import load_model
# import streamlit as st
# import matplotlib.pyplot as plt
# import tensorflow as tf
# from sklearn.preprocessing import MinMaxScaler  # Import MinMaxScaler

# model = tf.keras.models.load_model('my_model.h5')

# st.header('Stock Market Predictor')

# stock =st.text_input('Enter Stock Symnbol', 'GOOG')
# start = '2012-01-01'
# end = '2022-12-31'

# data = yf.download(stock, start ,end)

# st.subheader('Stock Data')
# st.write(data)

# data_train = pd.DataFrame(data.Close[0: int(len(data)*0.80)])
# data_test = pd.DataFrame(data.Close[int(len(data)*0.80): len(data)])

# # from sklearn.preprocessing import MinMaxScaler
# scaler = MinMaxScaler(feature_range=(0,1))

# pas_100_days = data_train.tail(100)
# data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
# data_test_scale = scaler.fit_transform(data_test)

# st.subheader('Price vs MA50')
# ma_50_days = data.Close.rolling(50).mean()
# fig1 = plt.figure(figsize=(8,6))
# plt.plot(ma_50_days, 'r')
# plt.plot(data.Close, 'g')
# plt.show()
# st.pyplot(fig1)

# st.subheader('Price vs MA50 vs MA100')
# ma_100_days = data.Close.rolling(100).mean()
# fig2 = plt.figure(figsize=(8,6))
# plt.plot(ma_50_days, 'r')
# plt.plot(ma_100_days, 'b')
# plt.plot(data.Close, 'g')
# plt.show()
# st.pyplot(fig2)

# st.subheader('Price vs MA100 vs MA200')
# ma_200_days = data.Close.rolling(200).mean()
# fig3 = plt.figure(figsize=(8,6))
# plt.plot(ma_100_days, 'r')
# plt.plot(ma_200_days, 'b')
# plt.plot(data.Close, 'g')
# plt.show()
# st.pyplot(fig3)

# x = []
# y = []

# for i in range(100, data_test_scale.shape[0]):
#     x.append(data_test_scale[i-100:i])
#     y.append(data_test_scale[i,0])

# x,y = np.array(x), np.array(y)

# predict = model.predict(x)

# scale = 1/scaler.scale_

# predict = predict * scale
# y = y * scale

# st.subheader('Original Price vs Predicted Price')
# fig4 = plt.figure(figsize=(8,6))
# plt.plot(predict, 'r', label='Original Price')
# plt.plot(y, 'g', label = 'Predicted Price')
# plt.xlabel('Time')
# plt.ylabel('Price')
# plt.show()
# st.pyplot(fig4)
import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
import tensorflow as tf
from sklearn.preprocessing import MinMaxScaler

model = tf.keras.models.load_model('my_model.h5')

st.header('Stock Market Predictor')

stock = st.text_input('Enter Stock Symbol', 'GOOG')
start = '2012-01-01'
end = '2022-12-31'

@st.cache_data
def load_data(ticker, start_date, end_date):
    data = yf.download(ticker, start=start_date, end=end_date)
    data.reset_index(inplace=True)
    return data

data = load_data(stock, start, end)

if data is not None:
    st.subheader('Stock Data')
    st.write(data)

    data_train = pd.DataFrame(data.Close[0: int(len(data) * 0.80)])
    data_test = pd.DataFrame(data.Close[int(len(data) * 0.80): len(data)])

    scaler = MinMaxScaler(feature_range=(0, 1))
    data_training_array = scaler.fit_transform(data_train)

    pas_100_days = data_train.tail(100)
    data_test = pd.concat([pas_100_days, data_test], ignore_index=True)
    data_test_scale = scaler.fit_transform(data_test)

    st.subheader('Price vs MA50')
    ma_50_days = data.Close.rolling(50).mean()
    fig1 = plt.figure(figsize=(8, 6))
    plt.plot(ma_50_days, 'r', label='50-Day MA')
    plt.plot(data.Close, 'g', label='Closing Price')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    st.pyplot(fig1)

    st.subheader('Price vs MA50 vs MA100')
    ma_100_days = data.Close.rolling(100).mean()
    fig2 = plt.figure(figsize=(8, 6))
    plt.plot(ma_50_days, 'r', label='50-Day MA')
    plt.plot(ma_100_days, 'b', label='100-Day MA')
    plt.plot(data.Close, 'g', label='Closing Price')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    st.pyplot(fig2)

    st.subheader('Price vs MA100 vs MA200')
    ma_200_days = data.Close.rolling(200).mean()
    fig3 = plt.figure(figsize=(8, 6))
    plt.plot(ma_100_days, 'r', label='100-Day MA')
    plt.plot(ma_200_days, 'b', label='200-Day MA')
    plt.plot(data.Close, 'g', label='Closing Price')
    plt.xlabel('Date')
    plt.ylabel('Price')
    plt.legend()
    st.pyplot(fig3)

    x_test = []
    y_test = []
    for i in range(100, data_test_scale.shape[0]):
        x_test.append(data_test_scale[i - 100:i])
        y_test.append(data_test_scale[i, 0])
    x_test, y_test = np.array(x_test), np.array(y_test)
    predict = model.predict(x_test)
    scale_factor = 1 / scaler.scale_[0]
    predict = predict * scale_factor
    y_test = y_test * scale_factor

    st.subheader('Original Price vs Predicted Price (Test Data)')
    fig4 = plt.figure(figsize=(8, 6))
    plt.plot(y_test, 'g', label='Original Price')
    plt.plot(predict, 'r', label='Predicted Price')
    plt.xlabel('Time')
    plt.ylabel('Price')
    plt.legend()
    st.pyplot(fig4)

    # --- New Section for Specific Date Prediction ---
    st.subheader('Predict Price for a Specific Date')
    predict_date_str = st.text_input("Enter a date (YYYY-MM-DD) within the historical data to predict for:", end)

    if st.button("Predict Price"):
        try:
            predict_date = pd.to_datetime(predict_date_str)
            if predict_date in data['Date'].values:
                prediction_index = data[data['Date'] == predict_date].index[0]
                start_index = max(0, prediction_index - 100)
                past_100_days_for_prediction = data['Close'][start_index:prediction_index].values.reshape(-1, 1)

                if len(past_100_days_for_prediction) == 100:
                    scaled_past_100_days = scaler.transform(past_100_days_for_prediction)
                    input_for_prediction = np.array([scaled_past_100_days])
                    predicted_scaled_price = model.predict(input_for_prediction)
                    predicted_price = scaler.inverse_transform(predicted_scaled_price)[0][0]
                    st.write(f"Predicted closing price for {predict_date_str}: {predicted_price:.2f}")
                else:
                    st.warning(f"Not enough historical data (100 days) available before {predict_date_str} to make a prediction.")
            else:
                st.warning(f"{predict_date_str} is not within the loaded historical data range.")

        except ValueError:
            st.error("Invalid date format. Please use YYYY-MM-DD.")
else:
    st.error("Failed to load stock data. Please check the ticker and date range.")