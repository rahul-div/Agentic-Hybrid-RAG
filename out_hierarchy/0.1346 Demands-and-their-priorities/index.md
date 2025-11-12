## 0.1346 Demands and their priorities

|          | Periods   |   Periods | Periods   | Periods   |   Periods | Periods   | Periods   | Periods   |   Periods |
|----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|          | 0         |         1 | 2         | 3         |         4 | 5         | 6         | 7         |         8 |
| Demand   |           |       400 |           |           |       400 |           |           |           |       400 |
| Priority |           |         3 |           |           |         2 |           |           |           |         1 |

Example 1 illustrates the result of processing the highest priority demand. There is enough inventory to satisfy the demand, so the algorithm does not create new supply.

Example 1: Processing highest priority demand

|             | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|             | 0         | 1         | 2         | 3         | 4         | 5         | 6         | 7         | 8         |
| Inventory   | 400       |           |           |           |           |           |           |           |           |
| Available   | 400       | 400       | 400       | 400       | 400       | 400       | 400       | 400       | 400       |
| Capacity    |           | 100       | 100       | 100       | 100       | 100       | 100       | 100       | 100       |
| Load        |           |           |           |           |           |           |           |           |           |
| Supply      |           |           |           |           |           |           |           |           |           |
| Demand      |           |           |           |           |           |           |           |           | 400       |
| Priority    |           |           |           |           |           |           |           |           | 1         |
| SchedQty    |           |           |           |           |           |           |           |           | 400       |
| SchedStatus |           |           |           |           |           |           |           |           | 1         |

Example 2a illustrates the result of processing the second priority demand. Note that SKU availability is negative in period 8.

Example 2a: Processing second-priority demand

|             | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|             | 0         | 1         | 2         | 3         | 4         | 5         | 6         | 7         | 8         |
| Inventory   | 400       |           |           |           |           |           |           |           |           |
| Available   | 400       | 400       | 400       | 400       | 0         | 0         | 0         | 0         | -400      |
| Capacity    |           | 100       | 100       | 100       | 100       | 100       | 100       | 100       | 100       |
| Load        |           |           |           |           |           |           |           |           |           |
| Supply      |           |           |           |           |           |           |           |           |           |
| Demand      |           |           |           |           | 400       |           |           |           | 400       |
| Priority    |           |           |           |           | 2         |           |           |           | 1         |
| SchedQty    |           |           |           |           |           |           |           |           | 400       |
| SchedStatus |           |           |           |           |           |           |           |           | 1         |

The algorithm uses the negative availability to create the supply for the SKU. A supply is created so the SKU net availability is made at least zero.

Example 2b: Creating supply for second-priority demand

<!-- image -->

|   Periods |    |    |    |    |    |    |    |    |
|-----------|----|----|----|----|----|----|----|----|
|         0 |  1 |  2 |  3 |  4 |  5 |  6 |  7 |  8 |

|             | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| Inventory   | 400       |           |           |           |           |           |           |           |           |
| Available   | 400       | 400       | 400       | 400       | 0         | 0         | 0         | 0         | 0         |
| Capacity    |           | 100       | 100       | 100       | 100       | 100       | 100       | 100       | 100       |
| Load        |           |           |           |           |           | 100       | 100       | 100       | 100       |
| Supply      |           |           |           |           |           |           |           |           | 400       |
| Demand      |           |           |           |           | 400       |           |           |           | 400       |
| Priority    |           |           |           |           | 2         |           |           |           | 1         |
| SchedQty    |           |           |           |           | 400       |           |           |           | 400       |
| SchedStatus |           |           |           |           | 1         |           |           |           | 1         |

Similarly, when the algorithm processes a third-priority demand whose need date is earlier than those of the higher priority demands, it creates supplies when needed on the SKU as illustrated in Example 3a.

Example 3a: Processing a third-priority demand

|             | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|             | 0         | 1         | 2         | 3         | 4         | 5         | 6         | 7         | 8         |
| Inventory   | 400       |           |           |           |           |           |           |           |           |
| Available   | 400       | 0         | 0         | 0         | 0         | 0         | 0         | 0         | 0         |
| Capacity    |           | 100       | 100       | 100       | 100       | 100       | 100       | 100       | 100       |
| Load        |           | 100       | 100       | 100       | 100       | 100       | 100       | 100       | 100       |
| Supply      |           |           |           |           | 400       |           |           |           | 400       |
| Demand      |           | 400       |           |           | 400       |           |           |           | 400       |
| Priority    |           | 3         |           |           | 2         |           |           |           | 1         |
| SchedQty    |           | 400       |           |           | 400       |           |           |           | 400       |
| SchedStatus |           | 1         |           |           | 1         |           |           |           | 1         |

The algorithm uses the negative availability to create the supply for the SKU, as illustrated in Example 3b.

Example 3b: Creating supply for second-priority demand

|           |   Periods | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |
|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
|           |         0 | 1         | 2         | 3         | 4         | 5         | 6         | 7         | 8         |
| Inventory |       400 |           |           |           |           |           |           |           |           |

|             | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   | Periods   |   Periods |
|-------------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|-----------|
| Available   | 400       | 0         | 0         | 0         |           | -400      | -400      | -400      |      -400 |
| Capacity    |           | 100       | 100       | 100       | 100       | 100       | 100       | 100       |       100 |
| Load        |           | 100       | 100       | 100       | 100       | 100       | 100       | 100       |       100 |
| Supply      |           |           |           |           | 400       |           |           |           |       400 |
| Demand      |           | 400       |           |           | 400       |           |           |           |       400 |
| Priority    |           | 3         |           |           | 2         |           |           |           |         1 |
| SchedQty    |           | 400       |           |           | 400       |           |           |           |       400 |
| SchedStatus |           | 1         |           |           | 1         |           |           |           |         1 |

Order pegging is performed so the supplies are pegged to the demands closer to their scheduled dates. Supply-to-demand pegging is based on how close the supply available date is to the demand scheduled date. In Example 3:

The inventory is pegged to the third priority demand since it is closest to the scheduled date of that demand.

The supply in period 4 is pegged to the demand in period 4.

The supply in period 8 is pegged to the highest priority demand in period 8.

In the preceding examples, when processing the highest priority demand in period 8, no supply was created because the inventory was sufficient to meet that demand. However, after processing the later priority demands, the algorithm determined that the SKU demands would be better served by allocating the inventory to the demands closer to its available date while creating supplies closer to the higher priority demand in period 8. This functionality, enabled by SKU-Based Planning, allows better allocation of inventory and capacities in the supply chain to service the demands closer to their need dates, while respecting their user-defined priorities.

SPARQ

Does not support this feature.

