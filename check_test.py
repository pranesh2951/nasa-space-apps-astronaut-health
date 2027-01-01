import pandas as pd
from astro_ai import Monitor, BASE, clean, load_data

pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 50)

df = clean(load_data("test.csv"))
print("test rows:", len(df))
print(df["case"].value_counts().to_string(), "\n")

mon = Monitor()
pred = [mon.step(f"T{i}", r[BASE].to_dict())["case"] for i, (_, r) in enumerate(df.iterrows())]
df["pred"] = pred

ok = df["pred"] == df["case"]
sick = df["case"] != "nominal"
print(f"ACCURACY ON FRESH DATA: {ok.mean():.1%}")
print(f"missed problems (real case predicted nominal): {((df['pred'] == 'nominal') & sick).sum()} of {sick.sum()}")
print(f"false alarms (nominal predicted as a problem): {((df['pred'] != 'nominal') & ~sick).sum()} of {(~sick).sum()}\n")

per_case = ok.groupby(df["case"]).mean().sort_values()
print("accuracy per case (worst first):")
print(per_case.round(2).to_string(), "\n")

wrong = df[~ok].groupby(["case", "pred"]).size().sort_values(ascending=False).head(12)
print("most common mistakes (true case, predicted):")
print(wrong.to_string())

pd.crosstab(df["case"], df["pred"]).to_csv("test_confusion.csv")
df[~ok].to_csv("test_mistakes.csv", index=False)
print("\nsaved test_confusion.csv and test_mistakes.csv")