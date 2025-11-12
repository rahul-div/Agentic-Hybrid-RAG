## 0.673 Notes :

- l MAP does not use the ProductionYield:Eff column. To model time-phased production yields, use the Yield calendar.
- l If the co-product of a primary SKU has its own production method, it is not necessary that this production method is used first to create supply. The Generate Master Plan (MAP) process considers all production methods available to create supply for the SKU and selects the appropriate production method based on the priority assigned.
- l If the supply constraint is zero primary yield, CustOrder:MaxEarlyDur or FcstOrder:MaxEarlyDur is not considered when a plan in generated.

