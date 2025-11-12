## 0.1517 CTOBOM

| Item   | Subord   |   DrawQty | ConfigID   |
|--------|----------|-----------|------------|
| FG1    | INT1     |       1.5 | CTO1       |
| FG1    | INT3     |       2   | CTO2       |

After running the Generate Configure to Order process:

- l FG1\_CTO1 - has two subordinates as INT1, INT2 and two CustOrders of 400 Qty each on 1/7/2018 and 1/14/2018.
- l FG1\_CTO2 - has two subordinates as INT2, INT3 and two CustOrders of 400 Qty each on 1/21/2018 and 1/28/2018

Now running the Generate Forecast Order process for 28 days duration (weekly calendar) in CTO mode, the following is FcstOrder:

| Item   | Loc   | NeedDate   |   ConsumedQty |   Qty |   SeqNum |   Priority |
|--------|-------|------------|---------------|-------|----------|------------|
| INT1   | PL1   | 1/1/2018   |           300 |   700 |        1 |          1 |
| INT1   | PL1   | 1/8/2018   |           300 |   700 |        2 |          1 |
| INT1   | PL1   | 1/15/2018  |           300 |   700 |        3 |          1 |
| INT1   | PL1   | 1/22/2018  |           300 |   700 |        4 |          1 |
| INT2   | PL1   | 1/1/2018   |           400 |   600 |        1 |          1 |
| INT2   | PL1   | 1/8/2018   |           400 |   600 |        2 |          1 |
| INT2   | PL1   | 1/15/2018  |           400 |   600 |        3 |          1 |
| INT2   | PL1   | 1/22/2018  |           400 |   600 |        4 |          1 |
| INT3   | PL1   | 1/1/2018   |           400 |   600 |        1 |          1 |
| INT3   | PL1   | 1/8/2018   |           400 |   600 |        2 |          1 |
| INT3   | PL1   | 1/15/2018  |           400 |   600 |        3 |          1 |
| INT3   | PL1   | 1/22/2018  |           400 |   600 |        4 |          1 |

The Generate Forecast Order process considers weekly forecasts of 1000 each for intermediate items ITEM1, ITEM2, and ITEM3 as input, as the allocation is 25% for each week of a gross forecast of 4000 Qty. The process creates a dummy CustOrders of INT1, INT2, and INT3 with FcstSw=1.

The Parent:Subord BOM relationship between FG1\_CTO1 to INT1 is 1:1.5. So, for the total 800 Qty of FG1\_CTO1 CustOrders, 1200 (=800*1.5) INT1 dummy CustOrders with FcstSw=1 are created. These 1200 Qty of dummy CustOrders are adjusted as ConsumedQty of FcstOrders for INT1 (each of 300 Qty for four weeks=1200 Qty).

INT2 is the common subordinate for both CTO products FG1\_CTO1, FG1\_CTO2. The total CustOrders of 1600 Qty considering both the CTO products, there is 1600 Qty of dummy CustOrders with FcstSw=1 for INT2. These 1600 Qty of dummy CustOrders are adjusted as ConsumedQty of FcstOrders for INT2 (each of 400 Qty for four weeks=1600 Qty).

INT3 is the subordinate for FG1\_CTO2 and the Parent:Subord BOM relationship between FG1\_CTO2 to INT3 is 1:2. So, the total 800 Qty of FG1\_CTO2 CustOrders, 1600=(800*2) Qty of INT3 dummy CustOrders with FcstSw=1 are created. These 1600 Qty of dummy CustOrders are adjusted as ConsumedQty of FcstOrders for INT3 (each of 400 Qty for four weeks=1600 Qty).

Now all the forecasts are netted against CTO CustOrders and after running Master Plan, you should have separate supplies for CustOrders and forecasts.

