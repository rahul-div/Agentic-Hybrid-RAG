## 0.1403 Define an overtime cost

To define the cost of using a resource at regular time and over regular time, do the following:

1. Define a production capacity calendar (Cal:Type is 10) in the Cal table.
2. Define a pattern for this calendar in the CalPattern table.
3. For this calendar, define the following attributes in the CalAttribute:Attribute field:
4. l Avail: In CalAttribute: Value, specify the resource production capacity in regular time.
5. l OvertimeAvail-Level1: In CalAttribute:Value, define a production capacity for the first overtime level.
6. l OvertimeAvail-Level2: In CalAttribute: Value, define a production capacity for the second overtime level.
7. l OvertimeAvail-Level3: In CalAttribute: Value, define a production capacity for the third overtime level.
8. l Cost: In CalAttribute: Value, specify the cost of using the resource in regular time.
9. l OvertimeCost-Level1: In CalAttribute: Value, specify the cost of using the resource in the first overtime level.
10. l OvertimeCost-Level2: In CalAttribute: Value, specify the cost of using the resource in the second overtime level.
11. l OvertimeCost-Level3: In CalAttribute: Value, specify the cost of using the resource in the third overtime level.
12. l MinUtilization: In CalAttribute: Value, specify the minimum intended utilization of the resource.
13. l IdealUtilization: In CalAttribute: Value, specify the optimal utilization percentage of the resource.
14. l MaxUtilization: In CalAttribute: Value, specify the maximum intended utilization of the resource.
4. Associate this calendar to a resource by specifying this calendar name in the Res:Cal field.

Note : You can define up to three levels of overtime.

