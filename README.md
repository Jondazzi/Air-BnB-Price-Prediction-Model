# Los Angeles Airbnb Price Prediction
Predicting Airbnb listing prices from Los Angeles using machine learning on 45,000+ listings.

## Key Results
- Final XGBoost model scored **MAE $60.74, R² 0.731** on the test data, 56% reduction in error comapred to a baseline predicting the average price ($138.22 MAE)
- Restricting to listings under $500/night (the vast majority of the market), MAE drops to **$38.04**
- **A third of all listings show a meaningful pricing gap** (15.1% priced 25%+ below their predicted value, 18.4% priced 25%+ above their predicted value)
- Strongest predictors: amount of bedrooms/bathrooms and room type(Shared, private, etc)

## Business Problem
Airbnb owners often price listings based on gut feeling or by copying vaguely similar competitors, rather than what comparable properties actually earn. Using the trained model, I can compare each listing's actual price to its predicted market price to see how common mispricing actually is, and estimate how much revenue underpriced listings may be leaving on the table. This can also work in the other direction, if these owners are overpricing too much they may be losing revenue in the gaps where people aren't renting their property.

## About the Data
Sourced from Kaggle(45,533 raw listings, 25 columns). After removing missing prices, capping unrealistic outliers (below $20 & above $2,000/night), and dropping non typical listings (hotel rooms), the final dataset contains **36,567 listings**.

## General Approach
**EDA**
- Investigated price distribution and outliers. Capped prices between $20–$2,000 after finding the extreme tails were largely data errors or not representative of typical listings
- Correlation analysis and geographic visualization identified bedrooms, bathrooms, accommodates, and longitude as the strongest raw predictors
- Investigated general trends such as price distributions, common listings, etc

**Feature Engineering**
- Engineered `host_experience_years` from raw signup dates and `name_length` from listing titles, both showed weak individual signal
- Engineered `dist_to_beach` (haversine distance to the coast) after noticing raw longitude had high correlation but low model importance.

**Modeling**
- Compared 5 regression models; Linear Regression and Ridge underfit identically (R² 0.467), confirming the price relationship is non linear
- Random Forest, HistGradientBoosting, and XGBoost all performed comparably (~$70 MAE); XGBoost selected and tuned via RandomizedSearchCV
- Log transforming price (correcting right-skew) was one of the largest improvements, dropping MAE to $60.74

## Limitations
- Performance declines significantly for higher end, unique listings (>$500/night)
- This model was created a single fixed dataset, seasonal pricing effects cannot be captured with the available data
- The mispricing comparison flags *gaps* from typical pricing, not proof of an actual pricing mistake, some gaps may reflect valid factors the model can't see
- `dist_to_beach` uses one fixed reference point (Santa Monica Pier), not true distance to the nearest coastline, slightly overstating distance for other coastal areas like Long Beach.

## Next Steps
- Add a calendar based dataset to capture seasonal pricing patterns
- Create a feature that can caluclate distance to nearest beach, not just Santa Monica Pier.