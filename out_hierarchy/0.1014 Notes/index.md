## 0.1014 Notes:

- l If two resources are defined (one with volume and another with pallets) for a SKU in Storage requirement, the application prioritizes the volume-based storage (Storage class = 1) than the pallet-based storage as the resource load details are created based on the volume configuration in the Item table and storage class = 1 for resource.
- l If you select the Generate recommended shipments check box in Calculate Master Plan process page, resloadetails for storage load will be based on AltSupsdConstrProjOH which considers RecArriv as supply. If you Generate recommended shipments check box is not selected in Calculate Master Plan process page, resloadetails for storage load will be based on SupsdProjOH which considers the PlanArriv as supply.

