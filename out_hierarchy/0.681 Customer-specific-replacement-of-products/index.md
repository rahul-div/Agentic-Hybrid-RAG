## 0.681 Customer-specific replacement of products

For the introduction of a new version or product, your company may have certain rules for which it accepts the older product instead of the newer one, if inventory is available. For example, when introducing a new version of a product, certain customers may not accept the older product anymore, while other customers may accept either the older or newer product.

Supersession can model this scenario in multiple ways depending on how your company forecasts demand. For example:

- l If your company forecasts by customer (Demand Group), then you can set a flag on the DFU-toSKU map directing the Supersession logic as to whether you accept the older version.
- l If your company forecasts at a higher level than by customer, you can also set up a one-to-many DFU to DFU-to-SKU relationship and utilize the allocation factor (DFUToSKU:AllocFactor) setting to tell the Supersession logic the percentages of customers that will accept the old or new, versus only the new.

The following example illustrates how Supersession manages customer-specific replacement of products.

In this case, as in the earlier example, the electronics manufacturer decides to discontinue the Old CD Player (OLD-CDP) and replace it with a new product line (NEW-CDP).

The manufacturer forecasts at the base DFUToSKU:DmdUnit (CD Player), but creates two separate forecasts: one for its highest priority customer (RetailOne) and another for all other customers. For both DmdGroups, the manufacturer stops forecasting the old product in the week of 2/9 and starts forecasting the new product from the week of 2/16 (the marketing department intends to launch NEWCDP in the week of 2/16). The forecasts are shown in the following tables.

For DmdGroup = RetailOne, the forecasts for OLD-CDP and NEW-CDP are as follows:

| DmdUnit   |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 |   3/8 |
|-----------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| OLD-CDP   |    10 |     20 |     10 |     10 |    40 |    50 |      0 |      0 |     0 |     0 |
| NEW-CDP   |     0 |      0 |      0 |      0 |     0 |     0 |     50 |     20 |    60 |    20 |

For DmdGroup = AllOther (all other customers), the forecasts for OLD-CDP and NEW-CDP are as follows:

| DmdUnit   |   1/5 |   1/12 |   1/19 |   1/26 |   2/2 |   2/9 |   2/16 |   2/23 |   3/1 |   3/8 |
|-----------|-------|--------|--------|--------|-------|-------|--------|--------|-------|-------|
| OLD-CDP   |    30 |     40 |     20 |     30 |    20 |    60 |      0 |      0 |     0 |     0 |
| NEW-CDP   |     0 |      0 |      0 |      0 |     0 |     0 |     50 |     60 |    50 |    20 |

RetailOne, the most important customer, will not accept supply of the old product instead of the new one. However, the manufacturer can ship the old product to all other customers. This business rule is modeled using the DFU-to-SKU map (only some columns in the DFUToSKU are shown) as follows:

| DmdGroup   | DmdUnit   | Item    | Eff   | Disc   |   Alloc Factor |   ConvFactor | Supersede Sw   |
|------------|-----------|---------|-------|--------|----------------|--------------|----------------|
| RetailOne  | OLD-CDP   | OLD-CDP |       | 2/16   |              1 |            1 | -              |
| RetailOne  | NEW-CDP   | NEW-CDP | 2/16  |        |              1 |            1 | 0              |
| AllOther   | OLD-CDP   | OLD-CDP |       | 2/16   |              1 |            1 | -              |
| AllOther   | NEW-CDP   | NEW-CDP | 2/16  |        |              1 |            1 | 1              |

The SupersedeSw is set to 0 for the mapping of the RetailOne forecast for NEW-CDP, indicating that all the demand for NEW-CDP from RetailOne is non-supersedable.

In this case, after the Transfer Forecast process has been run, the forecasts for the SKUs corresponding to OLD-CDP and NEW-CDP are displayed in the following tables.

