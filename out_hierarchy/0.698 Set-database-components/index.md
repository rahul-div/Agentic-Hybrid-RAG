## 0.698 Set database components

If your system includes the Demand application, you bring in demand forecast data from that application using the DFUToSKUFcst table. If not, you must import demand forecast data from an external source to populate the SKUExternalFcst table.

1. Set parameters in the demand tables to specify the demands that are supersedable and those that are not, and to map your demand data from the DFU level to the SKU level. See Set up demand parameters for details on the columns you must set.
2. Set up a Supersession relationship by using the Supersession table. See Set up a Supersession relationship.

