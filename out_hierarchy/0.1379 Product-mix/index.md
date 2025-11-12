## 0.1379 Product mix

When a common resource is used to produce SKUs that belong to different SKU groups, the product mix feature controls the quantity of SKUs to be produced from each group or the resource capacity to be used by each group such that the resource is efficiently utilized across products. If there are demands, with the same priority, for the different SKUs in different SKU groups, without the product mix feature, the constrained resource capacity is utilized for the production that is cost effective and with a high production rate. Therefore, a specific SKU group is always impacted and the demands that pertain to the SKU group are not completely met.

The product mix feature is predominantly used in the metals and hi-tech industries.

To define the product mix parameters:

1. Group SKUs and enter the group details in the SKUGroup table.
2. For each SKU in the supply chain, enter an appropriate SKU group name in the SKU:SKUGroup column to associate the SKU with a SKU group.
3. For each SKU group defined, enter an appropriate resource name in the ResSKUGroup:Res column to associate a resource with the SKU group.

Note : If a resource is associated with n SKU groups, specify the resource capacity allocation for (n-1) SKU groups. The capacity that remains, after allocation to the (n-1) SKU groups, is allocated to the nth SKU group.

4. Define a Product Mix calendar as follows:

Note : When you define a Product Mix calendar, you should not define multiple minimum or maximum limits for a time bucket. For example, if a set of product mix limits are defined for the January to December period and another set of product mix limits are defined for the January to March period, in the overlapping period (January to March), the product mix feature may not function as expected.

- a. In the Cal table, enter the values to define a Product Mix calendar (Cal:Type is 25 ).
- b. In the CalPattern table, enter the CalPattern:StartDate and CalPattern:EndDate for the Product Mix calendar.

Note : For the Product Mix calendar, the actual pattern defined does not affect the Generate Master Plan process.

- c. In the CalAttribute:Attribute column, enter the following:
2. l 52 - ProdMix Min Allocation Factor : In the corresponding CalAttribute:Value column, enter the factor at least by which the resource is utilized for the associated SKU group.
3. l 53 - ProdMix Max Allocation Factor : In the corresponding CalAttribute: Value column, enter the factor up to which the resource can be utilized for the associated SKU group.

Note : If you enter a value only for 52 - ProdMix Min Allocation Factor, 53 ProdMix Max Allocation Factor is considered as 1 . If you enter a value only for 53 - ProdMix Max Allocation Factor, 52 - ProdMix Min Allocation Factor is considered as 0 .

5. In the ResSKUGroup: ProdMixCal column, enter the Product Mix calendar name.

