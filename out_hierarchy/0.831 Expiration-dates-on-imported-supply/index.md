## 0.831 Expiration dates on imported supply

When importing supply, you must specify the expiration dates, such as Inventory:ExpDate, SchedRcpts:ExpDate, VehicleLoadLine:ExpDate, and PurchOrder:ExpDate. The expiration date must be later than the scheduled supply, firm supply availability, or scheduled date. If it is earlier, an exception is generated and the supply is not considered by Enterprise Supply Planning.

