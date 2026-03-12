import pandas as pd
import numpy as np
df = pd.read_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\AlphaPulse_Financial_Dataset.csv.csv")
df.head()
price_df = df.pivot(index="Date", columns="Asset", values="Adj_Close")
returns_df = df.pivot(index="Date", columns="Asset", values="Log_Return")
returns_df.describe()
weights_dict = {
    "AAPL": 0.25,
    "JNJ": 0.20,
    "XOM": 0.20,
    "JPM": 0.20,
    "BTC-USD": 0.15
}
weights = np.array([weights_dict[col] for col in returns_df.columns])

portfolio_returns = returns_df.dot(weights)

cov_matrix = returns_df.cov()
print(cov_matrix)

portfolio_variance = np.dot(weights.T, np.dot(cov_matrix, weights))
portfolio_std = np.sqrt(portfolio_variance)
print("Portfolio Daily Volatility:", portfolio_std)

# Annual Return
annual_return = portfolio_returns.mean() * 252

annual_return_percent = annual_return * 100
print("Annual Return(%):", annual_return_percent)

annual_return_percent_df = pd.DataFrame({
    "Metric": ["Annual Return"],
    "Value": [annual_return_percent]
})

annual_return_percent_df.to_csv("annual_return_percent.csv", index=False)
annual_return_percent_df.to_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\annual_return_percent.csv")

# Annual Volatility
annual_volatility = portfolio_std * np.sqrt(252)

# Sharpe Ratio
sharpe_ratio = annual_return / annual_volatility
print("Sharpe Ratio:", sharpe_ratio)


# Sharpe Ratio CSV
sharpe_ratio_df = pd.DataFrame({
    "Metric": ["Sharpe Ratio"],
    "Value": [sharpe_ratio]
})
sharpe_ratio_df.to_csv("sharpe_ratio.csv", index=False)
sharpe_ratio_df.to_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\sharpe_ratio.csv")



rolling_volatility = portfolio_returns.rolling(window=30).std()

rolling_volatility_annual = rolling_volatility * np.sqrt(252)

import matplotlib.pyplot as plt

plt.figure(figsize=(10,5))
plt.plot(rolling_volatility_annual)
plt.title("30-Day Rolling Annualized Volatility")
plt.xlabel("Date")
plt.ylabel("Volatility")
plt.show()

mean_return = portfolio_returns.mean()
std_return = portfolio_returns.std()

num_simulations = 10000
num_days = 252   # 1 year forecast
initial_portfolio_value = 100000

simulated_returns = np.random.normal(
    mean_return,
    std_return,
    (num_days, num_simulations)
)

simulation_results = initial_portfolio_value * np.exp(
    np.cumsum(simulated_returns, axis=0)
)



print("Simulation completed!")

print(simulation_results.shape)


plt.figure(figsize=(10,6))
plt.plot(simulation_results[:, :100])  # plot first 100 paths
plt.title("Monte Carlo Simulation - Portfolio Value")
plt.xlabel("Days")
plt.ylabel("Portfolio Value")
plt.show()

final_values = simulation_results[-1, :]

VaR_95 = np.percentile(final_values, 5)

VaR_loss = initial_portfolio_value - VaR_95

print("VaR at 95% confidence:", VaR_loss)


plt.hist(final_values, bins=50)
plt.axvline(VaR_95, color='red', linestyle='dashed', linewidth=2)
plt.title("Monte Carlo Distribution of Portfolio Value")
plt.xlabel("Portfolio Value")
plt.ylabel("Frequency")
plt.show()

returns_df.to_csv("daily_returns.csv")
returns_df.to_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\daily_returns.csv")

rolling_volatility_annual.to_csv("rolling_volatility.csv")
rolling_volatility_annual.to_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\rolling_volatility_annual.csv")

final_values_df = pd.DataFrame(final_values, columns=["Final_Portfolio_Value"])
final_values_df.to_csv("monte_carlo_distribution.csv", index=False)
final_values_df.to_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\final_values_df.csv")

var_df = pd.DataFrame({
    "Metric": ["VaR_95"],
    "Value": [VaR_loss]
})
var_df.to_csv("var_value.csv", index=False)
var_df.to_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\var_df.csv")

corr_matrix = returns_df.corr()
corr_matrix.to_csv("correlation_matrix.csv")
corr_matrix.to_csv(r"C:\Users\divya\OneDrive\Pictures\Documents\project 2 data analytics\corr_matrix.csv")

