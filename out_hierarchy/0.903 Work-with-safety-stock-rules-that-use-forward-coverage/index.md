## 0.903 Work with safety stock rules that use forward coverage

Six of the eight safety stock rules use forward coverage in calculating the safety stock value:

- l Rule 2 (Duration forward coverage for adjusted independent demand)
- l Rule 3 (Duration forward coverage for total demand)
- l Rule 4 (Total forward coverage plus statistical safety stock for independent demand)
- l Rule 6 (Duration forward coverage for adjusted forecasted customer orders)
- l Rule 7 (Forward coverage for total independent demand)
- l Rule 8 (Forward coverage for total independent demand and statistical safety stock)

All these rules calculate the number of units of demand within the forward coverage duration. Rule 2 uses adjusted independent demand, Rules 3 and 4 use total demand, and Rules 7 and 8 use total independent demand.

The system can use either a single safety stock forward coverage duration over the entire planning horizon, or a time-phased forward coverage duration. With a single forward coverage duration, the system calculates demand from the beginning of the planning period over the duration specified in SKUSafetyStockParam:SSCov.

A time-phased coverage duration allows you to specify a different coverage duration for different portions of the planning horizon. This feature is valuable for companies that want to specify a longer coverage duration for specific periods of peak demand and a shorter duration when demand is lower.

To use one safety stock forward coverage duration over the planning horizon, leave the Safety Stock Template column in the SKUSafetyStockParam table blank (SKUSafetyStockParam:SSTemplate).

