## 0.1371 4. INVENTORY\_REALLOCATION\_LOT\_HORIZON

FG2

INV - O

KM1

FG1

US01

D1 - 100

Day 10

- l Restricts inventory reallocation triggered due to ask date on the SKU
- l Number of days ahead of plan date when inventory reallocation must be triggered

KM2

- l Earlier demands can benefit more from inventory reallocation than later demands

D2 - 1000

Day 50

- l Restricts inventory reallocation based on lot produce time
- l Lots produced later than this number of days beyond plan current not be considered for inventory reallocation
5. INVENTORY\_REALLOCATION\_QUANTITY\_THRESHOLD: The minimum lot quantity for inventory reallocation

10

50

Inventory Reallocation will be enabled in the rootcause algorithm as well in SPARQ. This enables SPARQ to generate more accurate rootcauses. The use case is illustrated in the following example.

Example

