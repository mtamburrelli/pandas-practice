import pandas as pd
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.linear_model import LinearRegression as lnreg
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import seaborn as sns

path = '/home/mistahmambs/.cache/kagglehub/datasets/themrityunjaypathak/pandas-practice-dataset/versions/1/data.csv'


df = pd.read_csv(path)
print(df.head(10))
print(df.describe(include='all'))

df['Date'].unique()
df_group1 = df[['Pulse', 'Maxpulse', 'Calories']]
print(df_group1.head())

grp_text = df_group1.groupby(['Pulse', 'Maxpulse', 'Calories'], as_index=False).mean()
print(grp_text)

grp_pivot = grp_text.pivot(index='Calories',columns='Maxpulse')
print(grp_pivot)

grp_pivot.fillna(0,inplace=True)
print(grp_pivot)

plt.pcolor(grp_pivot, cmap='RdBu')
plt.colorbar()
plt.show()

pearson_coef, p_value = stats.pearsonr(df['Maxpulse'], df['Pulse'])
print("The Pearson Correlation Coefficient is", pearson_coef, " with a P-value of P =", p_value)  

f_value, p_value = stats.f_oneway(df_group1['Maxpulse'], df_group1['Pulse'])
print("The F-value is", f_value, " with a P-value of P =", p_value)

lm = lnreg()
X = df_group1[['Maxpulse']]
Y = df_group1[['Pulse']]
lm.fit(X, Y)
print(lm.coef_)
print(lm.intercept_)

Yhat = lm.predict(X)
plt.scatter(X, Y)
plt.plot(X, Yhat)
plt.show()

print(df.columns)

lm = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("regressor", lnreg())
])

X = df_group1[['Maxpulse']]
Y = df_group1[['Pulse']]
lm.fit(X, Y)

# Access the LinearRegression inside pipeline
print(lm.named_steps['regressor'].coef_)
print(lm.named_steps['regressor'].intercept_)

X = df_group1[['Maxpulse']]
Y = df_group1[['Pulse']]
lm.fit(X, Y)
print(lm.named_steps['regressor'].coef_)
print(lm.named_steps['regressor'].intercept_)

Yhat = lm.predict(X)

plt.scatter(X, Y)
plt.plot(X, Yhat)
plt.show()

# Second regression
Z = df[['Duration','Calories']]
lm.fit(Z, df['Maxpulse'])
Yhat = lm.predict(Z)

sns.regplot(x='Duration', y='Calories', data=df)
plt.ylim(0,)
plt.xlabel("Duration (minutes)")   
plt.ylabel("Calories Burned")      
plt.title("Calories vs Duration")  
plt.show()

sns.residplot(x='Duration', y='Calories', data=df)
plt.xlabel("Duration (minutes)")   
plt.ylabel("Calories Burned")    
plt.show()


