## 0.1318 WIP flush and product substitution

If a relationship is defined in the Supersession table to model product substitution where a new product is defined as the replacement of a product and if WIP flush is enabled, the inventory available for the old product is first flushed to meet the demand of the new product and then fresh production of the new product starts. To enable this, in the objective set defined, Minimize use of substitute items objective must be placed after the WIP Flush start marker and Minimize fresh starts objectives. This ensures that

WIP flush is given priority over product substitution. If the supersession relationship is a hard phase-in and phase-out relationship in which the inventory of the old product must not be used to meet the demand of the new product, the Minimize use of substitute items objective must be placed before the WIP Flush objectives.

