## 0.608 Define regular and overtime resource capacity

1. Define a production capacity calendar (Cal:Type is 10) in the Cal table.
2. Define a pattern for this calendar in the CalPattern table.
3. For this calendar, enter the following attributes in the CalAttribute:Attribute column, to define the regular capacity of a resource:
4. l 6 - Avail : In the corresponding CalAttribute:Value column, enter the production capacity of the resource during regular time.

Note : For a handling resource, you can define a minimum utilization percentage but not an ideal or maximum utilization percentage.

- l 14 - Minimum Utilization : In the corresponding CalAttribute:Value column, enter the minimum intended utilization percentage (in decimal value, after the total capacity is calculated) of the resource.

Note : You can specify the minimum utilization for a resource, as a percentage of the total available capacity. When the Generate Master Plan process is run, the solver tries to meet demands by utilizing the resource more than the minimum utilization percentage for each time bucket.

- l 15 - Ideal Utilization : In the corresponding CalAttribute:Value column, enter the optimal utilization percentage of the resource.

Note : You can specify the target (ideal) utilization for a resource, as a percentage of the total available capacity.

- l 16 - Maximum Utilization : In the corresponding CalAttribute:Value column, enter the maximum intended utilization percentage of the resource.

Note : You can specify the maximum utilization for a resource, as a percentage of the total available capacity.

4. In addition to the previous attributes, enter the following attributes in the CalAttribute:Attribute column, to define the overtime capacities of the resource:
2. l 7 - OvertimeAvail-Level1 : In the corresponding CalAttribute:Value column, enter the production capacity for the first overtime level.
3. l 8 - OvertimeAvail-Level2 : In the corresponding CalAttribute:Value column, enter the production capacity for the second overtime level.
4. l 9 - OvertimeAvail-Level3 : In the corresponding CalAttribute:Value column, enter the production capacity for the third overtime level.

