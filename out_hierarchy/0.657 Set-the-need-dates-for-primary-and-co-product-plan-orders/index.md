## 0.657 Set the need dates for primary and co-product plan orders

The Need date of a supply populated is the bucket where projected available is about to fall below zero.

However, when primary and co-product plan orders are created, they have same Scheduled date and Need date. Projected available for the Primary SKU and Co-product SKU can go negative at different points of time.

Therefore, among the primary plan order and all its co-product plan orders, the first or earliest point of time is determined as the need date for all plan orders (for example, a primary plan order and all its coproduct plan orders).

