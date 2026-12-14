# Customer Segmentation using K-Means Clustering

A Python project that segments customers based on their age, annual income and spending behavior using K-Means clustering. It finds the best number of clusters, profiles each segment, and visualizes the results.

## Features

- Generates a sample dataset of 200 customers (no external CSV needed)
- Scales the data with `StandardScaler`
- Finds the best number of clusters using the **Elbow Method** and **Silhouette Score**
- Groups customers into segments with **K-Means**
- Prints a profile (average age, income, spending) for each segment
- Visualizes segments with a scatter plot and a **PCA** 2D view
- Saves the final result to `customers_segmented.csv`

## Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn
- Matplotlib

## Project Structure

```
customer-segmentation/
├── customer_segmentation.py    # main program
├── customers_segmented.csv     # output (created after running)
└── README.md
```

## Installation

1. Clone the repository:
   ```
   git clone https://github.com/<your-username>/customer-segmentation.git
   cd customer-segmentation
   ```
2. Install the required libraries:
   ```
   pip install pandas numpy matplotlib scikit-learn
   ```

## How to Run

```
python customer_segmentation.py
```

Close each graph window to move on to the next step. The segment tables are printed in the terminal.

## How It Works

1. **Data creation:** 200 sample customers are generated across five behavior groups.
2. **Preprocessing:** Age, Annual Income and Spending Score are standardized.
3. **Choosing k:** The Elbow Method and Silhouette Score are plotted for k = 2 to 10.
4. **Clustering:** K-Means is trained with k = 5.
5. **Analysis:** The average values of each segment are printed.
6. **Visualization:** Segments are plotted by income vs. spending score and in a PCA view.

## Customer Segments

| Segment | Income | Spending | Suggested Action |
|---|---|---|---|
| Premium customers | High | High | Loyalty programs, exclusive offers |
| Careful spenders | High | Low | Targeted promotions |
| Young enthusiasts | Low | High | Discounts, trending products |
| Average customers | Mid | Mid | Regular engagement |
| Low priority | Low | Low | Low-cost marketing |

## Output

- Elbow and Silhouette plots
- Customer segments scatter plot
- PCA view of segments
- `customers_segmented.csv` with a `Segment` column for each customer

## Using a Real Dataset

To use the Mall Customers dataset from Kaggle, replace the data creation section with:

```python
df = pd.read_csv("Mall_Customers.csv")
```

Make sure the file has the columns `Age`, `Annual Income (k$)` and `Spending Score (1-100)`.

## Future Improvements

- Add Power BI / dashboard visualizations
- Include Gender and purchase history as features
- Try other algorithms such as DBSCAN or Hierarchical Clustering

## Author

**Yashoda Nanda Kishore C**
