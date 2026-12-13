# ShopMind Product Recommendation System

ShopMind is an interactive Streamlit app that recommends products using content-based filtering. It combines TF-IDF text similarity from product names, categories, brands, and descriptions with product ratings to rank results.

## Features

- Natural-language preference search
- Product-to-product similarity recommendations
- Category filtering
- Configurable recommendation count from 1 to 12
- Built-in demo catalog
- CSV catalog upload
- CSV data validation and catalog preview
- Unit tests for ranking and filtering behavior

## How recommendations work

The `ProductRecommender` class creates a TF-IDF matrix using unigrams and bigrams, English stop-word removal, and sublinear term frequency.

- Preference searches rank products by 75% text similarity and 25% normalized rating.
- Similar-product searches rank candidates by 85% text similarity and 15% normalized rating.
- The source product is excluded from similar-product results.
- Empty preference queries return the highest-rated products, with lower prices used as a tie-breaker.

## Project structure

```text
app.py                 Streamlit user interface
recommender.py         Product validation and recommendation logic
data/products.csv      Built-in demo product catalog
tests/test_recommender.py
                       Unit tests
Recomend.ipynb         Placeholder Jupyter notebook
requirements.txt       Python dependencies
```

## Requirements

- Python 3.10 or newer
- Windows PowerShell or a compatible terminal

## Install and run

From the project directory, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Start the app:

```powershell
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`.

## Using the app

1. Use **Search preferences** to enter a description such as `wireless headphones for travel`.
2. Choose a category in the sidebar or keep **All** selected.
3. Adjust **Number of recommendations** to change the result count.
4. Use **Find similar products** to select a catalog item and find comparable products.
5. Upload a CSV from the sidebar to replace the built-in demo catalog.
6. Expand **View catalog** to inspect the active catalog.

## CSV format

Uploaded catalogs must contain these columns:

```text
product_id,name,category,description,price,brand,rating
```

The recommender also applies these rules:

- `product_id` values must be unique.
- `category`, `description`, and `brand` can be blank and receive default values.
- `price` must be numeric and valid.
- `rating` is numeric and is filled with `0` when missing.
- An empty or fully invalid dataset is rejected.

Example:

```csv
product_id,name,category,description,price,brand,rating
P001,Wireless Headphones,Electronics,Bluetooth noise-cancelling headphones,129.99,SoundWave,4.7
P002,Cotton Pillow,Bedding,Soft memory foam pillow,39.99,CloudRest,4.6
```

## Run tests

```powershell
python -m unittest discover -s tests -p "test_*.py"
```
