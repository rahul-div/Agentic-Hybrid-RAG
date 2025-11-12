## 0.263 Copy To:

- l Item : Specify the new item to be created. You can specify multiple items, using the separator specified in system properties.
- l Location : Specify the destination location where you want to copy the Item or SKU. You can specify multiple locations, using the separator specified in system properties. You can also click to search for and select an existing location.

Select data to include in copy : Select the tables to include while copying. This section is disabled if you select Copy SKU under Copy Options section.

- l Effective date : Specify the start date when the record becomes effective. Enter the start of the active period of the copied record.

Select Use global effective date to set a common date for all tables that are created or select Use unique effective dates to specify effective dates for the tables individually.

- l Discontinue date : Specify the date to mark the end of the active period of the copied record. Select Use global discontinue date to set a common date for all tables that are created or select Use unique discontinue dates to specify discontinue dates for the tables individually.

Note : If you select unique effective and discontinue dates and you do not enter the effective/discontinue dates values when you select the following options, the dates of the source SKU are retrieved from the database.

- l Production : Select this option to copy the BOM of SKU, production method, and production step details from the BOM, CPPFamily, ProductionMethod, and ProductionStep tables.
- o Include Parents : Select to copy the parent relationships for a subordinate item in a SKU. Only one level (the immediate parent) is copied.
- o Include Subordinates : Select to copy the subordinate relationships for a parent item in a SKU. Only one level (the immediate sub-ordinates) is copied. Specify the effective and discontinue dates for production records.
- l Sourcing : Select to copy the sourcing information for the SKU from the Sourcing table.
- o Include Sources : Select to copy source information for the SKUs.
- o Include Destinations : Select to copy destination information for the SKUs. Specify the effective and discontinue dates for sourcing records.
- l Dynamic Deployment Source : Select to copy any dynamic deployment source records for the original SKUs from the DynDepSrc table.
- o Include Sources : Select to copy source information for the SKUs.
- o Include Destinations : Select to copy destination information for the SKUs.

Specify the effective and discontinue dates for dynamic deployment source records.

Note : This option is only available for Fulfillment.

- l Supersession : Select to copy any supersession records for the original SKUs from the Supersession table. Specify the effective and discontinue dates for the supersession records.

Note : This option is only available for Fulfillment.

- l DFU to SKU Map : Select to copy any DFU-to-SKU records for the original SKUs from the DFUToSKU table. Specify the effective and discontinue dates for DFU-to-SKU records.

Note : This option is only available for Fulfillment.

- l Purchase Method : Select to copy any purchase method records for the original SKUs from PurchMethod table. Specify the effective and discontinue dates for purchase records.

Note : This option is only available for Enterprise Supply Planning.

