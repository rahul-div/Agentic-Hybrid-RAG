## 0.611 MAP

Supports modeling the regular and overtime resource capacities.

When sufficient supply to meet demands is not created using the regular capacity, the overtime capacity is used. MAP supports only two overtime levels. In a constrained scenario where the regular capacity is not sufficient to generate enough supply to meet demands, MAP tries to pre-build using the earlier available capacity till the pre-build limit is reached. If even pre-build does not generate sufficient supply, overtime capacities are used on the need date. Before using the overtime capacity, MAP creates a plan order for the maximum possible quantity, using regular capacity. For the remaining quantity, MAP creates a plan order for the maximum possible quantity, using the first overtime level. If there is still insufficient supply, MAP creates a plan order for the balance quantity, using the second overtime level.

