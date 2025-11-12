## 0.680 New product

You can also use the Supersession feature when your company is moving to a new product that is not part of the same base product; for example, if you are introducing a new product line in the market place for an older product line, such as replacing an older-style CD player with a new CD player. In this case, you can create an entirely new DFU for the new product and manage the transition between DFUs only, not using DFU-to-SKU maps. You are forecasting an entirely new product while discontinuing or phasing out the forecasting of the older product.

In this case, you set up DFUs and DFU-to-SKU maps to reflect the new effective and discontinue dates of when you expect to begin shipping and selling the newer product. These dates are usually determined by the marketing department and, may not consider current inventory levels of the older product.

The following example illustrates how Supersession manages the transition from an older product to a new product.

An electronics manufacturer is replacing an old-style CD player (OLD-CDP) with a new CD player (NEWCDP). Unlike the example for the previous case, the DFU for the new CD player is different from the DFU for the old CD player. The manufacturer is planning the product transition around the week starting 2/2. Forecasting on the DFU corresponding to the old product is discontinued after the week of 1/26 and the forecast of the DFU corresponding to the new product starts from 2/2. This scenario is illustrated in the following table.

| DFU     |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 |   3/8 |
|---------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| OLD-CDP |    10 |     20 |     10 |     30 |     0 |     0 |      0 |      0 |     0 |     0 |
| NEW-CDP |     0 |      0 |      0 |      0 |    20 |    30 |     10 |     40 |    50 |    60 |

The DFUtoSKU map (see the DFUToSKU table) is set up so that the DFU corresponding to the old product (OLD-CDP) maps to the SKU corresponding to the old product (Item = OLD-CDP). The DFU corresponding to the new product maps to the SKU corresponding to the new product (NEW-CDP). You must ensure that all demand for the new product is supersedable by setting the DFUToSKU:SupersedeSw to 1 for the new product.

In this case, after the Transfer Forecast process has run, the forecasts for the SKUs corresponding to OLD-CDP and NEW-CDP are as follows:

| SKU     |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 |   3/8 |
|---------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| OLD-CDP |    10 |     20 |     10 |     30 |     0 |     0 |      0 |      0 |     0 |     0 |
| NEW-CDP |     0 |      0 |      0 |      0 |    20 |    30 |     10 |     40 |    50 |    60 |

You must now set up a Supersession relationship between OLD-CDP and NEW-CDP to indicate that the inventory of OLD-CDP can be used to meet the demand for the inventory of NEW-CDP. You set up the supersession relationship to reflect this scenario by adding a row in the Supersession table, as follows:

| Item    | AltItem   | Loc   | Eff   | Disc   | AltItem Priority   | DmdUsage Rule   |
|---------|-----------|-------|-------|--------|--------------------|-----------------|
| NEW-CDP | OLD- CDP  |       | 2/2   |        |                    |                 |

In this case, the effective date (Eff) column indicates that the supplies of OLD-CDP can be used to meet the demand of NEW-CDP starting on 2/2.

Now, assume that the inventory level of OLD-CDP (on-hand quantity) is 150 units. When Calculate Master Plan runs with the Supersession modeling, it consumes 70 units of on-hand inventory of OLDCDP to meet the demand of OLD-CDP (until the week starting 1/26) leaving 80 units remaining. Therefore, Calculate Master Plan uses 80 units of OLD-CDP to cover the demand of NEW-CDP through the weeks of 2/2, 2/9, 2/16 and part of 2/23, but starts generating replenishments for NEW-CDP from the week of 2/23 after using up supply of the old item completely.

For SKU:Item = OLD-CDP, with SKU:OH = 150, the results are as follows:

|               |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 |   3/8 |
|---------------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| Demand        |    10 |     20 |     10 |     30 |     0 |     0 |      0 |      0 |     0 |     0 |
| Replenishment |     0 |      0 |      0 |      0 |     0 |     0 |      0 |      0 |     0 |     0 |
| ProxyDemand   |     0 |      0 |      0 |      0 |    20 |    30 |     10 |     20 |     0 |     0 |
| SupsdProjOH   |   140 |    120 |    110 |     80 |    60 |    30 |     20 |      0 |     0 |     0 |

In the previous table, note that SupsdProjOH stays at 30 after 2/9, indicating that 30 units of the OLDCDP are retained by the supersession logic and are not used to satisfy the demand of NEW-CDP.

The projection ProxyDemand projects the demand of other items (in this case, NEW-CDP) that is fulfilled with supply of this item (OLD-CDP). However, if the demand on the other item is a continuous demand (that is, it is forecast over a duration) then it is displayed as a discrete value in the ProxyDemand column on the substitute item.

For SKU:Item = NEW-CDP, the results are as follows:

|               |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 |   3/8 |
|---------------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| Demand        |     0 |      0 |      0 |      0 |    20 |    30 |     10 |     40 |    50 |    60 |
| Replenishment |     0 |      0 |      0 |      0 |     0 |     0 |      0 |     20 |    50 |    60 |
| ProxySupply   |     0 |      0 |      0 |      0 |    20 |    30 |     10 |     20 |     0 |     0 |
| SupsdProjOH   |     0 |      0 |      0 |      0 |     0 |     0 |      0 |      0 |     0 |     0 |

Note : The projection Proxy Supply displays the supplies of other items (in this case, OLD-CDP) that are used to satisfy the demand of this item (NEW-CDP).

