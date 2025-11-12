## 0.1369 Example :

Consider a scenario where:

- l Total lead time for producing a product FG = 15 days
- l Inventory on FG = 100 units and infinite supply on RM
- l Demand (D1) for 100 units on Day 30 with priority as 1
- l Demand (D2) for 100 units on Day 10 with priority as 2

As Agile-Workflows is Order-By-Order planning, D1 is satisfied using 100 units of FG inventory. D2 is delayed as it is required within the lead time of the manufacturing and there is no inventory of FG. However, if D1 is planned using fresh production of FG since the due date is beyond the lead time, D2 can be met.

With ALLOW\_INVENTORY\_REALLOCATION = JIT, the inventory on FG is used to satisfy D2 while D1 is planned using fresh manufacture of FG.

If D2 has a due date of 14, then the inventory reallocation is not performed as it can delay D1, which is not appropriate as per prioritization. Also, if the inventory on FG is available only on Day 11, which means that D2 is delayed even after inventory reallocation, inventory reallocation is not performed as it is JIT planning and not Delay Demand planning.

