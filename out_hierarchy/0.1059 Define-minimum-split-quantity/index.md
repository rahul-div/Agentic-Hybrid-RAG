## 0.1059 Define minimum split quantity

When more than one method (Production, Sourcing, or Purchase) is needed to meet a demand, the minimum split quantity can reduce the likelihood of creating excess supply. If demand is greater than the minimum split quantity, the system always respects the minimum split quantity, even when multiple supply methods are used. If the demand is less than the minimum split quantity, the system creates supply only for the demand quantity. MinQty columns are used to specify the minimum split quantity when this feature is enabled. See Define methods.

To use this feature, you must specify minimum split quantities in the following columns:

- l ProductionMethod:MinQty (for make methods)
- l Sourcing:MajorShipQty (for move methods)
- l PurchMethod:MinQty (for buy methods)

When you are ready to calculate the plan, set the Minimum Order Switch Off switch on the Calculate Master Plan process page.

The following examples illustrate how this feature changes the resulting plan.

Example 1: Demand greater than minimum quantity

In this example, the following values are used:

- l Demand = 1100 in Period 2
- l Minimum quantity = 400

When minimum split quantity is off, if two supply methods are required to meet a demand, the system uses all available capacity on the first supply method, then at least the minimum quantity on the second supply method. As illustrated in this example, the result can be that excess supply is planned.

|                                     |   Period 1 |   Period 2 |   Period 3 |   Period 4 |
|-------------------------------------|------------|------------|------------|------------|
| Supply method 1: Available capacity |          0 |       1000 |       1000 |       1000 |
| Supply method 1: Load               |          0 |       1000 |          0 |          0 |
| Supply method 2: Available capacity |       1000 |       1000 |       1000 |       1000 |
| Supply method 2: Load               |          0 |        400 |          0 |          0 |

Enable minimum split quantity to prevent the building of excess supply by planning the minimum quantity on the second supply method, and then planning the remainder of the demand on the first supply method.

Example 2: Demand less than minimum quantity

|                                     |   Period 1 |   Period 2 |   Period 3 |   Period 4 |
|-------------------------------------|------------|------------|------------|------------|
| Supply method 1: Available capacity |          0 |       1000 |       1000 |       1000 |
| Supply method 1: Load               |          0 |        700 |          0 |          0 |
| Supply method 2: Available capacity |       1000 |       1000 |       1000 |       1000 |
| Supply method 2: Load               |          0 |        400 |          0 |          0 |

In this example, the following values are used:

- l Demand = 200 in Period 2
- l Minimum quantity = 400

When the minimum split quantity feature is off, the system does not make a quantity less than the minimum. In this example, the result is that excess supply is planned.

|                                     |   Period 1 |   Period 2 |   Period 3 |   Period 4 |
|-------------------------------------|------------|------------|------------|------------|
| Supply method 1: Available capacity |          0 |       1000 |       1000 |       1000 |
| Supply method 1: Load               |          0 |        400 |          0 |          0 |
| Supply method 2: Available capacity |       1000 |       1000 |       1000 |       1000 |
| Supply method 2: Load               |          0 |          0 |          0 |          0 |

When the minimum split quantity feature is on, the system meets exactly the demand quantity, not the minimum quantity.

Example 3: Constraints before the need date

|                                     |   Period 1 |   Period 2 |   Period 3 |   Period 4 |
|-------------------------------------|------------|------------|------------|------------|
| Supply method 1: Available capacity |          0 |       1000 |       1000 |       1000 |
| Supply method 1: Load               |          0 |        200 |          0 |          0 |
| Supply method 2:                    |       1000 |       1000 |       1000 |       1000 |
| Supply method 2: Load               |          0 |          0 |          0 |          0 |

In this example, capacity before the demand need is constrained. The following values are used:

- l Demand = 1000 in Period 2
- l Minimum quantity = 400
- l Meet early duration on Priority 2 supply method = 1 period

If the minimum split quantity feature is off, the system creates loads that are equal to the minimum. In this case, enabling minimum split quantity has the same result. That is, when the total demand is greater than the minimum split quantity, the system tries to create orders greater than or equal to the minimum, even when multiple supply methods are used.

|                                     |   Period 1 |   Period 2 |   Period 3 |   Period 4 |
|-------------------------------------|------------|------------|------------|------------|
| Supply method 1: Available capacity |          0 |        400 |        400 |        400 |
| Supply method 1: Load               |          0 |        400 |        400 |          0 |
| Supply method 2: Available capacity |          0 |        400 |        400 |        400 |
| Supply method 2: Load               |          0 |        400 |          0 |          0 |

