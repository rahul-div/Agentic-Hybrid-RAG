## 0.1476 Example :

Consider a SKU RM-at-Plant (infinite supply SKU). The SKU is manufactured into FG using two alternate paths.

- l The primary path production method is PROD1, it is a single step production with the associated resource as R1, the production rate is 1 and it has a daily capacity of 100 units, and the production duration is one day.
- l The alternate path production method is PROD2, it is a single step production with the associated resource as R2, the production rate is 1 and it has a daily capacity of 100 units, and the production duration is one day.

There is a customer order of 2000 units on Day 10, the maximum early duration is 4 days and the maximum late duration is zero days. If the master plan is generated in the smart unconstrained plan mode, SPARQ first generates a constrained plan and if the demand is unmet, SPARQ plans the unmet quantity in the unconstrained mode.

In the example, the plan can generate 100 units of FG just-in-time and by pre-building on the primary path it can make 400 units as the maximum early duration is 4 days. Therefore, in the constrained mode it can make 500 units in the primary path and 500 units in the alternate path. 1000 units of the customer order is met in the constrained mode and the rest 1000 units of unmet quantity is planned in the unconstrained mode by overloading the primary path. In the ResLoadDetail table, the resource quantity for R1 from Day 5 to Day 8 (for each day) is 100 units and on Day 9 it is 1100 units. The resource quantity for R2 from Day 5 to Day 9 (for each day) is 100 units.

During the smart unconstrained planning, only the resource in the primary path can be overloaded.

During the smart unconstrained plan run, by default all materials are considered to be hard constrained. Only the upstream SKUs which do not have any supply methods and infinite supply SKUs are considered to have the infinite supply during the Smart ICMP plan.

