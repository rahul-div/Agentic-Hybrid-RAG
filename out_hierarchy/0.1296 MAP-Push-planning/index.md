## 0.1296 MAP Push planning

When the Generate Master Plan (MAP) process is run, after supplies are created to meet demands and safety stock requirements, the MAP solver performs the following:

1. Uses MAP clean-up strategies and cleans the excess on-hand inventory in all SKUs. This is performed by modifying the supply methods that are upstream of the SKU.
2. Uses MAP resolver strategies and handles the excess on-hand supply at various SKUs. This is performed by pushing the excess supply through supply methods that are downstream of a SKU whose SKU:StorableSw or SKUEffInventoryParam:MaxOH is 0 .

