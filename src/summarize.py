import pandas as pd
d = pd.read_csv("results/attacks.csv"); d["key"] = d.attack + "_" + d.level.astype(str)
order = [a for a in dict.fromkeys(d.key)]
n = d.groupby("method").image.nunique()
print("images per method:", n.to_dict())
print("\nMEAN BIT_ACC"); print(d.pivot_table(index="key", columns="method", values="bit_acc").reindex(order).round(3).to_string())
print("\nSUCCESS RATE % (bit_acc >= 29/32)"); print((100 * d.pivot_table(index="key", columns="method", values="success")).reindex(order).round(1).to_string())
