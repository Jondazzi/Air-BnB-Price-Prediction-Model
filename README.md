# Los Angeles Airbnb Price Prediction
Predicting Airbnb listing prices from Los Angeles using machine learning on 45,000+ listings.

## Process
- Cleaned and filtered 45,000+ listings, removing outliers, null values, and unrealistic prices
- Performed EDA to identify key price drivers through correlation analysis and visualizations
- Engineered features including listing name length and host experience years
- Compared 5 models: Linear Regression, Ridge, Random Forest, HistGradientBoosting, XGBoost
- Applied log transformation to target variable to handle right skewed price distribution
- Tuned XGBoost and HistGradientBoosting with RandomizedSearchCV

## Results
- Final XGBoost model achieved **MAE: $60.94, RMSE: $135.02, R²: 0.727**
- Model predicts listings under $500 with MAE of only $37.85
- Strongest price predictors: number of bedrooms, room type, and bathrooms
- Coastal properties (western longitude) have significantly higher prices as expected

## Key Findings
- Bel-Air ($796/night median), Beverly Crest ($713), and Malibu ($675) are the most expensive neighborhoods
- Entire home/apt dominates the market (75%+ of listings) at a median of $184/night
- Private rooms are the most consistent budget option at $70/night
- Geographic coordinates (latitude/longitude) outperform neighborhood labels as price predictors

## Future Improvements
- Engineer proximity-to-beach feature from coordinates
- Better handling of luxury listings (>$500) which hurt overall MAE



Limitation: Seasonality