# Zomato Data Exploratory Analysis Project

# Step 1 - Importing all the required Libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# Step 2 - Loading the Dataset

ProjectPath = Path(__file__).parent
DatasetPath = Path(__file__).parent / "zomato_data.csv"

df = pd.read_csv(DatasetPath)
print("Dataset loaded successfully")

print("First few records are : ")
print(df.head())

print("Shape of dataset : ")
print(df.shape)

print("Information of the dataset : ")
print(df.info())

print("Statistical summary of dataset : ")
print(df.describe(include="all"))


# Step 3 - Data Cleaning & Preperation

# 1. Convert the rate column to a numeric data type

def HandleRate(value):
    value = str(value).split('/')
    value = value[0]
    return float(value)
df["Rate"] = df["Rate"].apply(HandleRate)
print(df.head())


# 2. Standardize column names 

df.columns = df.columns.str.lower()
print(df.info())

# 3. Rename the cost column

df.rename(
    columns = {'approx_cost(for two people)' : 'approx_cost'},
    inplace = True
)

# 4. Checking for missing values and duplicate records

print("Missing Values are : ")
print(df.isnull().sum())
print("Duplicate rows : ", df.duplicated().sum())



# Step 4 - Exploratory Data Analysis

# 1. How many customer votes has each restaurant type recieved?

grouped_data = df.groupby('listed_in(type)')['votes'].sum()
print("Customer votes for each restaurant type : ")
print(grouped_data)


# 2. How many restaurant offer table booking?

result = df['book_table'].value_counts()
print("Restaurant offer table booking : ")
print(result)

plt.pie(result, autopct= '%1.1f%%', labels=result.index)
plt.title("Table Booking Availability")
plt.legend(result)
plt.savefig(ProjectPath / "TableBooking_PieChart.png", dpi=300, bbox_inches="tight")
plt.show()


# 3. Which five restaurants have the highest number of votes?

top5 = df.nlargest(5, 'votes')
print(top5[['restaurant name', 'votes']])

plt.figure(figsize=(8,7))
plt.bar(top5['restaurant name'], top5['votes'])
plt.title("Number of votes")
plt.xlabel("Restaurant name")
plt.ylabel("Votes")
plt.legend(top5)
plt.savefig(ProjectPath / "HighestVote_Bar.png", dpi=300, bbox_inches="tight")
plt.show()


# 4. Is there a relationship between restaurant ratings and customer votes?

plt.scatter(df["rate"], df["votes"])
plt.title("Relationship between ratings and votes")
plt.xlabel("Rating")
plt.ylabel("Votes")
plt.grid()
plt.savefig(ProjectPath / "RelationshipRatingsAndVotes_scatter.png", dpi=300, bbox_inches="tight")
plt.show()


# 5. What is the average rating for each restaurant type?

avg_vote = df.groupby('listed_in(type)')['rate'].mean()
print("Average rating for each restaurant : ")
print(avg_vote.sort_values(ascending=False))


# 6. What type of restaurant do the majority of customers order from?

sns.countplot(x= df['listed_in(type)'])
plt.title("Customer order in restaurant")
plt.xlabel("Type of restaurant")
plt.ylabel("Count of orders")
plt.savefig(ProjectPath / "CustomerOrder_countplot.png", dpi=300, bbox_inches="tight")
plt.show()


# 7. What ratings do restaurants most commonly recieve?

plt.hist(df['rate'], bins=10)
plt.title("Rating distribution")
plt.savefig(ProjectPath / "Ratings_Histogram.png", dpi=300, bbox_inches="tight")
plt.show()


# 8. Which restaurant type has the highest average cost for two people?

result = df.groupby('listed_in(type)')['approx_cost'].mean()
print("Average cost for restaurant : ")
print(result.sort_values(ascending=False))


# 9. Which order mode - online or offline - gets better ratings?

sns.boxplot(x='online_order', y='rate', data=df)
plt.title("Ratings by order mode")
plt.savefig(ProjectPath / "OrderWiseRatings_BoxPlot.png", dpi=300, bbox_inches="tight")
plt.show()


# 10. Which restaurant types have more offline-ordering records?

pivot_table = df.pivot_table(
    index= 'listed_in(type)',
    columns= 'online_order',
    aggfunc= 'size',
    fill_value=0
)

print("Offline ordering in restaurant : ")
print(pivot_table)

sns.heatmap(
    pivot_table, 
    annot=True, 
    cmap="YlGnBu", 
    fmt="d"
)
plt.title("Heatmap")
plt.xlabel("Online oreder")
plt.ylabel("listed_in(type)")
plt.savefig(ProjectPath / "Offline-OnlineRecords_Heatmap.png", dpi=300, bbox_inches="tight")
plt.show()