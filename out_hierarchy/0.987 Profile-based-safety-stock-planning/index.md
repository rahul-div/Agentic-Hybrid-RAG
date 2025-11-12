## 0.987 Profile based safety stock planning

SPARQ will not create or import the stock orders and will use the entries from SKUEffInventoryParam to create the safety stock profile. To enable this method, set SAFETYSTOCKORDER\_SUPPORT property in SRE\_NODE\_CONFIG\_PROPS should be set to false .

The prerequisites for SPARQ to support safety stock planning:

- l SAFETYSTOCKORDER\_SUPPORT property should be set to false in the SRE\_NODE\_CONFIG\_PROPS.
- l Item and Loc combination in the SKUSafetyStockParam table should have the SSRule as 11.
- l Item and Loc combination in the SKUEffInventoryParam table should have the effective date and MinSSQty.
- l SPARQ will not import the StockOrders or the stock order plan.
- l SPARQ supports safety stock during the base plan import from other solvers (MAP or LPOpt) and also during the incremental planning.
- l After pegging the demands, SPARQ calculates the excess quantity available at the SKU and splits that quantity to Safety Stock (as configured in the SKUEffInventoryParam) and excess supply.
- l The excess supply remained after pegging the safety stock is displayed in the material workbench in the ProjAvail measure correspondingly.

