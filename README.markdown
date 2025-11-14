# Supervised Learning Project - Electric Vehicle Price Prediction

## I. Business Use Case: Estimating Electric Vehicle Market Price

The primary goal of this project is to predict the market price (in Euros) of electric vehicles (EVs) using a regression model based on their core technical specifications.

The predictive model developed in this project could serve as a powerful tool for several key stakeholders in the automotive industry:

- Inform Manufacturer Pricing: Allow manufacturers to benchmark and simulate the market price of a new configuration. By inputting a "virtual" technical sheet (battery size, range, acceleration), they can understand its competitive price positioning before production.

- Empower Consumers: Provide a transparent estimation tool for buyers (new or used) to assess whether a vehicle's asking price is fair relative to its objective technical performance, strengthening their negotiating position.

- Guide Product Development: Help product teams quantitatively understand how much value the market places on each characteristic. This answers critical questions like, "How much market value does an extra 100 km of Range add?" or "What is the price impact of improving Fast_charge speed by 10%?"

- Assess Asset Value: Allow fleet managers, insurers, and financial analysts to estimate the value of an EV based on its specifications, which is crucial for depreciation models and asset valuation.

The regression model developed learns to estimate a continuous numerical value (the price) based on its features, serving as a critical tool for market analysis and strategic valuation.

## II. Dataset Description

### II.a. Original Dataset

The original dataset is an initial scrape containing key technical and market information for various electric vehicles, sourced from ev-database.org. We retrieved the dataset directly from Kaggle: https://www.kaggle.com/datasets/fatihilhan/electric-vehicle-specifications-and-prices.

The raw dataset contains 9 features:

- Battery: The total battery capacity in kWh (e.g., 75, 60.5).

- Car_name: The model name of the vehicle (e.g., Tesla Model Y Long Range Dual Motor).

- Car_name_link: The URL link to the vehicle's database page.

- Efficiency: Energy consumption in Wh/km (e.g., 172, 183).

- Fast_charge: The speed of fast charging, in km/min (e.g., 670, 370).

- Price DE.: The sale price in Germany (in Euros), which serves as the basis for our target (e.g., 59017, 44625).

- Range: The vehicle's estimated real-world autonomy in km (e.g., 435, 330).

- Top_speed: The vehicle's maximum speed in km/h (e.g., 217, 160).

- acceleration..0.100.: The acceleration time from 0 to 100 km/h, in seconds (e.g., 5, 7.3).

### II.b. Cleaned Dataset

After an initial data cleaning phase, the dataset was prepared specifically for the machine learning task.

This preparation involved:

- Removing non-predictive columns (Car_name, Car_name_link).

- Renaming columns for clarity (e.g., Price DE. to Price, acceleration..0.100. to Acceleration).

- Handling missing data (e.g., imputing a NA value in Fast_charge with the column median).

- Reorganizing columns to place the target variable last.

Our features (X) for this ML project are the following 6 columns. These are the technical inputs the model will use to make its prediction:

- Battery

- Efficiency

- Fast_charge

- Range

- Top_speed

- Acceleration

The Car_name and Car_name_link columns were intentionally dropped. While the model name (e.g., 'Tesla Model Y') is highly correlated with price, including it would cause the model to simply memorize brand pricing. This would defeat the project's goal, which is to understand the value derived from technical specifications (what the car can do), not just its brand name (what the car is called).

Finally, Price (formerly Price DE.) is our target variable (y). This is the continuous, numerical value that the regression model will be trained to estimate.

### II.c. Final Dataset for ML

The df_prepared dataset is the final, machine-learning-ready table created by applying our EDA insights directly to the df_cleaned dataframe. This preparation involved two key steps: first, it dropped all rows where the original Price was missing to ensure a complete target set. Second, to normalize the skewed distributions for modeling, it replaced the original Price, Fast_charge, and Acceleration 0-100 columns with their new log-transformed versions (named Price_log, Fast_charge_log, and Acceleration_log). This final dataset—containing only the Battery, Efficiency, Range, Top_speed features plus these new log-transformed columns—is then saved as EV_cars_ready_for_ML.csv to be used directly by the training script.

## III. Modeling & Iterations

The script.py script first trains a simple baseline model and then iterating to a more complex and powerful model to measure the improvement. Both models are trained on the same EV_cars_ready_for_ML.csv dataset.

### III.a. Baseline: LinearRegression

This model serves as our simple, fast starting point. It's good at finding linear trends but struggles with complex, non-linear relationships.

- Features: All 6 features from df_prepared (e.g., Battery, Range, Acceleration_log).

- Pre-processing: StandardScaler (applied via a pipeline).

- Model: LinearRegression()

- Validation: 5-fold cross-validation (on the train set) and a final evaluation on the held-out test set.

### III.b. First Iteration: RandomForest

This model is our first iteration, designed to improve upon the baseline. As a tree-based ensemble, it is excellent at capturing the complex, non-linear interactions between features (e.g., how the value of Battery and Range combine).

What was changed?

-> Model: Switched from LinearRegression to RandomForestRegressor.

Why was it changed?

The EDA (Step 4, Scatter Plots) showed relationships that were not perfectly linear, suggesting a non-linear model would be more powerful.

RandomForest is a robust, high-performance model that is less sensitive to outliers than LinearRegression (even after log-transforms).

Impact on Metrics:
The results from out/score.txt show a dramatic improvement, confirming our hypothesis. The RandomForest model is clearly superior.

## Final Model & Results

The complete results and model comparison are saved in out/score.txt.

This project successfully addressed the Business Use Case defined concerning EVs. The initial goal was to determine if an EV's market price could be accurately estimated solely from its technical specifications, separate from brand identity.

Machine learning provided a definitive "yes" by executing three key steps:

- EDA to validate the BUC: Our analysis confirmed that features like Range, Battery, and Acceleration have a very strong, quantifiable correlation with Price. This proved the problem was solvable with the available data.

- Feature Engineering to make the data usable: The EDA also found that the data was heavily skewed. Applying log-transformations to Price, Fast_charge, and Acceleration was a critical step that made the underlying relationships clearer for a model to learn, directly leading to lower error.

- Model Iteration to deliver a powerful solution: Our final RandomForest model (R²: 0.8995, MAE: ~€8k) dramatically outperformed the LinearRegression baseline (R²: 0.7205, MAE: ~€12.8k). This proves that an advanced, non-linear model was required to capture the complex interactions between features and demonstrates the value of iterating.

In conclusion, the project delivered a robust regression model capable of explaining 90% of an EV's price variance from its specs alone. This model is a successful implementation of the BUC, providing a powerful tool for manufacturers, consumers, and product teams to objectively assess vehicle value in the market.