## 0.1060 Example 4: Constraints after the need date

In this example, the following values are used:

- l Demand = 1300 in Period 2
- l Minimum quantity = 400
- l Meet late duration = 2 periods

With the minimum split quantity feature enabled, the system does not create a supply order that is less than the minimum, even though there is enough capacity within the meet late duration value.

|                                     |   Period 1 |   Period 2 |   Period 3 |   Period 4 |
|-------------------------------------|------------|------------|------------|------------|
| Supply method 1: Available capacity |          0 |        500 |          0 |          0 |
| Supply method 1: Load               |          0 |        500 |          0 |          0 |
| Supply method 2: Available capacity |          0 |        500 |        200 |        200 |
| Supply method 2: Load               |          0 |        500 |          0 |          0 |

