from tools import orders, weekly

ids = [72940, 72956, 72919, 72955, 72954]
for p in orders[orders["Order Id"].isin(ids)]["Product Name"].unique():
    print("\n", p)
    print(weekly[weekly["Product Name"] == p][["Date", "Daily Demand"]].tail(6))

print(orders.groupby("Shipping Mode")["Late_delivery_risk"].mean())