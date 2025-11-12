## 0.1297 MAP clean-up strategies

When the clean-up strategies are run, the SKUEffInventoryParam:MaxOH value is respected based on the field of the SRE\_NODE\_CONFIG\_PROPS table in the WWF (Foundation) schema.

- l Excess on hand at end (EOHAE) clean-up : This is the first strategy that is run after the supply plan is generated. When the Generate Master Plan (MAP) process is run, the lot-size constraints may cause excess supplies to be created in the SKUs. This strategy removes the excess supply that remains in SKUs, till the end of the planning horizon. The excess quantity is cleaned up only if it is more than the incremental lot-size defined for the supply method. The supply methods that create the excess inventory at the end of the planning horizon are deleted from the supply plan, provided the supply carried over from a previous supply method is sufficient to meet the demand for which the original supply was created.
- l Excess on hand (EOH) clean-up : This strategy is run after the EOHAE clean-up. To enable this strategy, use the field in the SRE\_NODE\_CONFIG\_PROPS table of the WWF (Foundation) schema. EOH clean-up removes the temporary excess supply at a SKU. A temporary excess is an excess supply that remains in a SKU only for a specific duration; it is consumed by a later demand or consuming operation.

After all demands are planned and the EOHAE clean-up is performed, the supply operation that creates the temporary excess supply is delayed (to a time bucket where the supply is actually consumed by demands) so that the temporary excess is not created. The supply operation is delayed if the demands met by this supply are not affected.

