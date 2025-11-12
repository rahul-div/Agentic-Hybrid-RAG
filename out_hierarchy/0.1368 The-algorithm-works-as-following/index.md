## 0.1368 The algorithm works as following:

1. Demand Planning is attempted at JIT. If Promise for any SKU is 0, then Hard Pegged Inventory Reallocation is invoked.
2. Fetches the lots from cache that are consumed after the ask time and produced before the ask time.
3. Sorts these lots from latest to earliest. The rationale behind this sort is that if the algorithm is not able to reallocate the latest lot, then algorithm will not be able to reallocate the earlier ones too.
4. For each lot, plan is attempted on the consume time upstream of the Lot's Buffer.
5. If Lot Qty &gt; Ask Qty, then splits the lot and does inventory reallocation ask for the Ask Qty.
6. If Lot Qty = Ask Qty, then does inventory reallocation ask for the Ask Qty.
7. If Lot Qty &lt; Ask Qty, then does inventory reallocation ask for the Lot Qty.
8. If the plan is successful, then:
- a. Links the fresh production to the original consumer.
- b. Links the lot to the ask buffer and gives full promise for inventory reallocation ask.
9. If the plan is partially successful, then:
- a. Links the fresh production to the original consumer.
- b. Ends the inventory reallocation and promises the partial quantity for the inventory reallocation ask.
10. If the plan is unsuccessful, then ends the Inventory reallocation and promise 0 for the inventory

reallocation ask.

11. If the Lot Qty &lt; Ask Qty and if plan was successful, then moves to the next lot in the sorted list.

Inventory reallocation is not invoked if the lower priority demand is planned on time by fresh production as it adversely affects performance.

