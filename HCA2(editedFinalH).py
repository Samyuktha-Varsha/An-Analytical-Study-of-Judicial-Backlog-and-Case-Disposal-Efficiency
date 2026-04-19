

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


#Data Preprocessing
df_raw = pd.read_excel('/Users/samy/Documents/Pyhton ToolBox/Law And Admin1 DataSet1 copy1-Practice Excel.xlsx', sheet_name='Sheet 1 - Law And Admin1 DataSe', header=0)
df_raw.columns = df_raw.iloc[0]
df = df_raw.drop(0).reset_index(drop=True).copy()
df.columns = df.columns.str.strip()
num_cols = df.columns[4:]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors='coerce')

rename = {
    'Pending Cases For A Period Of 0 To 1 Years':  'Pend_0_1',
    'Pending Cases For A Period Of 1 To 3 Years':  'Pend_1_3',
    'Pending Cases For A Period Of 3 To 5 Years':  'Pend_3_5',
    'Pending Cases For A Period Of 5 To 10 Years': 'Pend_5_10',
    'Pending Cases For A Period Of 10 To 20 Years':'Pend_10_20',
    'Pending Cases For A Period Of 20 To 30 Years':'Pend_20_30',
    'Pending Cases Over 30 Years':                 'Pend_30plus',
    'Total Pending Cases (Additional)':            'Total_Additional',
    'Pending Cases - Total':                       'Total_Pending',
    'Original Pending Cases':                      'Orig_Pending',
    'Pending Appeal Cases':                        'Appeal_Pending',
    'Pending Application Cases':                   'App_Pending',
    'Pending Execution Cases':                     'Exec_Pending',
    'Cases Pending At Appearance Or Service-Related Stage':          'Stage_Appearance',
    'Cases Pending At Compliance Or Steps Or Stay Stage':            'Stage_Compliance',
    'Cases Pending At Evidence Or Argument Or Judgement Stage':      'Stage_Evidence',
    'Cases Pending At Pleadings Or Issues Or Charge Stage':          'Stage_Pleadings',
    'Cases Instituted In Last Month':  'Cases_Instituted',
    'Cases Disposed In Last Month':    'Cases_Disposed',
    'Cases Filed By Senior Citizens':  'Senior_Citizen',
    'Cases Filed By Women':            'Women_Cases',
}
df.rename(columns=rename, inplace=True)
print("=" * 60)
print("DATA PREPROCESSING SUMMARY")
print("=" * 60)
print(f"Shape           : {df.shape}")
print(f"States          : {df['State'].nunique()}")
print(f"Districts       : {df['District'].nunique()}")
print(f"Case Types      : {df['Case Type'].unique()}")
print(f"Years           : {df['Year'].unique()}")
print(f"Missing Values  : {df.isna().sum().sum()}")
print(f"Duplicate Rows  : {df.duplicated().sum()}")

df_total = df[df['Case Type'] == 'Total'].copy()
df_civil  = df[df['Case Type'] == 'Civil'].copy()
df_crim   = df[df['Case Type'] == 'Criminal'].copy()
print(f"\nTotal rows (Case Type=Total)   : {len(df_total)}")
print(f"Civil rows                     : {len(df_civil)}")
print(f"Criminal rows                  : {len(df_crim)}")


#EDA
total_state = df_total.groupby('State')['Total_Pending'].sum().sort_values(ascending=False)
print("\nTop 10 States by Total Pending Cases:")
print(total_state.head(10).to_string())
dur_cols = ['Pend_0_1','Pend_1_3','Pend_3_5','Pend_5_10','Pend_10_20','Pend_20_30','Pend_30plus']
dur_total = df_total[dur_cols].sum()
print("\nPending Cases by Duration:")
print(dur_total.to_string())
cat_cols = ['Orig_Pending','Appeal_Pending','App_Pending','Exec_Pending']
cat_total = df_total[cat_cols].sum()
print("\nPending Cases by Category:")
print(cat_total.to_string())
stage_cols = ['Stage_Appearance','Stage_Compliance','Stage_Evidence','Stage_Pleadings']
stage_total = df_total[stage_cols].sum()
print("\nPending Cases by Stage:")
print(stage_total.to_string())
instituted = df_total['Cases_Instituted'].sum()
disposed   = df_total['Cases_Disposed'].sum()
print(f"\nTotal Instituted (last month) : {instituted:,.0f}")
print(f"Total Disposed   (last month) : {disposed:,.0f}")
print(f"Clearance Rate               : {disposed/instituted*100:.1f}%")


#Linear Regression
print("\n" + "=" * 60)
print("SIMPLE LINEAR REGRESSION")
print("=" * 60)
reg_df = df_total[['Cases_Instituted','Cases_Disposed','Total_Pending', 'Stage_Evidence','Stage_Appearance']].copy()

#Handling NAs
for col in reg_df.columns:
    reg_df[col] = reg_df[col].fillna(reg_df[col].mean())
X = reg_df[['Cases_Instituted']].values
y = reg_df['Cases_Disposed'].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)
mse  = mean_squared_error(y_test, y_pred)
mae  = mean_absolute_error(y_test, y_pred)
r2   = r2_score(y_test, y_pred)
print(f"Coefficient : {lr.coef_[0]:.4f}")
print(f"R² Score    : {r2:.4f}")
print("\nInterpretation: For every 1 additional case instituted,")
print(f"  {lr.coef_[0]:.3f} cases are disposed (R²={r2:.3f})")
print(f"Mean Absolute Error (MAE): {mae:.4f}")
print(f"Mean Squared Error (MSE): {mse:.4f}")
sns.set_theme(style="whitegrid")
plt.figure(figsize=(10,6))

sizes = reg_df['Total_Pending'] / reg_df['Total_Pending'].max() * 300

scatter = plt.scatter(reg_df['Cases_Instituted'], reg_df['Cases_Disposed'], s=sizes, c=reg_df['Total_Pending'], cmap='mako', alpha=0.7)
plt.style.use('dark_background')

x_line = np.linspace(reg_df['Cases_Instituted'].min(), reg_df['Cases_Instituted'].max(), 100)
y_line = lr.predict(x_line.reshape(-1,1))
plt.plot(x_line, y_line, color='black', linewidth=2)

cbar = plt.colorbar(scatter)
cbar.set_label("Total Pending Cases")

plt.title("Regression: Cases Instituted vs Disposed")
plt.xlabel("Cases Instituted")
plt.ylabel("Cases Disposed")
plt.tight_layout()
plt.show()

#palette for graphs
MAIN_BLUE   = "#2563EB"
SOFT_BLUE   = "#60A5FA"
GREEN       = "#10B981"
RED         = "#EF4444"
PURPLE      = "#8B5CF6"
ORANGE      = "#F59E0B"
UNIFORM_PALETTE = [MAIN_BLUE, SOFT_BLUE, PURPLE, ORANGE, GREEN, RED]
sns.set_palette(UNIFORM_PALETTE)
sns.set_style("whitegrid")

# ── Obj 1 ──────────────────────────────────────────────────
#To analyse the trend of total pending court cases across different states
top20 = total_state.head(20).sort_values()
plt.figure(figsize=(10,6))
sns.barplot(x=top20.values, y=top20.index, palette="mako") 
plt.title("Top 20 States by Pending Cases")
plt.xlabel("Total Pending Cases")
plt.ylabel("States")
plt.show()

#----------------Obj 2---------------------
#To examine how pending cases are distributed across different time durations
dur_labels = ['0-1 yr','1-3 yrs','3-5 yrs','5-10 yrs','10-20 yrs','20-30 yrs','30+ yrs']
plt.figure(figsize=(10,6))
colors = sns.color_palette("mako", len(dur_labels))
plt.bar(dur_labels, dur_total.values, color=colors)
plt.title("Pending Cases by Duration")
plt.xlabel("Duration")
plt.ylabel("Number of Cases")
plt.xticks(rotation=30)
plt.show()

# --------- Objective 3-------
#To evaluate judicial efficiency across states by comparing the number of cases instituted and cases disposed
sns.set_style("whitegrid")
state_eff = df_total.groupby('State')[['Cases_Instituted','Cases_Disposed']].sum()
state_eff['Clearance_Rate'] = (state_eff['Cases_Disposed'] / state_eff['Cases_Instituted']) * 100
state_eff = state_eff.sort_values('Cases_Instituted', ascending=False).head(20)
state_eff_reset = state_eff.reset_index()
state_melted = state_eff_reset.melt(id_vars='State', value_vars=['Cases_Instituted', 'Cases_Disposed'], var_name='Type', value_name='Cases')
plt.figure(figsize=(10,6))
sns.barplot(data=state_melted, x='State', y='Cases', hue='Type', palette=[MAIN_BLUE, RED])
plt.title("Cases Instituted vs Disposed (Top 20 States)")
plt.xticks(rotation=45)
plt.ylabel("Number of Cases")
plt.tight_layout() 
plt.show()

# --------Objective 4---------
#To identify which category of cases contributes most to the total backlog
sns.set_style("whitegrid")
cat_labels = ['Original','Appeal','Application','Execution']
cat_vals = cat_total.values
plt.figure(figsize=(6,6))
colors = sns.color_palette("mako", len(cat_labels))
wedges, texts, autotexts = plt.pie(cat_vals, labels=cat_labels, autopct='%1.1f%%', startangle=140, colors=colors, pctdistance=0.75, wedgeprops=dict(edgecolor='white', linewidth=1.5))
for at in autotexts:
    at.set_color('white')
    at.set_fontsize(13)
plt.title("Case Category Contribution to Total Backlog")
plt.show()

#-------obj 5---------
#To analyse which stage of the judicial process has the highest number of pending cases
stage_cols = ['Stage_Appearance', 'Stage_Compliance', 'Stage_Evidence', 'Stage_Pleadings']
heat_df = df_total.groupby('State')[stage_cols].sum()
top_states = heat_df.sum(axis=1).sort_values(ascending=False).head(10).index
heat_df = heat_df.loc[top_states]
heat_df.columns = ['Appearance','Compliance','Evidence','Pleadings']
plt.figure(figsize=(10,6))
sns.heatmap(heat_df, cmap='mako', annot=True, fmt='.0f', linewidths=0.5)

plt.title("Pending Cases by Stage Across Top States")
plt.xlabel("Judicial Stage")
plt.ylabel("State")
plt.show()

# -----------Clearance Rate---------
state_eff_sorted = state_eff.sort_values('Clearance_Rate')
plt.figure(figsize=(10,6))
sns.barplot(x=state_eff_sorted['Clearance_Rate'], y=state_eff_sorted.index, palette=[MAIN_BLUE, RED])
plt.axvline(100, linestyle='--')
plt.title("Clearance Rate by State")
plt.xlabel("Clearance Rate (%)")
plt.ylabel("State")
plt.show()