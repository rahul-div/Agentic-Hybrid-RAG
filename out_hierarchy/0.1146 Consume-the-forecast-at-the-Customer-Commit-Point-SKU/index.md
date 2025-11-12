## 0.1146 Consume the forecast at the Customer Commit Point SKU

In certain business scenarios, there are several variants of the finished good, depending on patterns and options, making it difficult to forecast demand for each individual pattern or combination of options. In these scenarios, the forecast is calculated at a certain SKU that can be turned into any of the final finished good SKUs as required. A typical case of such a business scenario is that of dinner plates that can have a few base colors and sizes but that have several different patterns that can be printed on the base colors to create different finished goods. The SKU at which the forecast is calculated is designated as the Customer Commit Point (CCP) SKU.

In addition to the demand for various different finished good SKUs that depend on a CCP SKU, there can also be demand for the CCP SKU itself. The forecast at the CCP SKU is calculated for all dependent demands and independent demands that are applicable for that particular SKU.

MAP, LPOpt, SPARQ

Support modeling forecast orders.

