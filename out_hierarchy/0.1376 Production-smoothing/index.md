## 0.1376 Production smoothing

This feature equalizes the usage of the resource for which a production smoothing calendar is defined, over a specified time period. The purpose of production smoothing is to reduce large variations in resource usage between adjacent time buckets. Production smoothing is a step by step process. The various steps are defined by the production smoothing bands. First, the resource is smoothed based on the highest band's tolerance values (the least constraining band) and then by the subsequent bands. Between adjacent bands, the solver tries to maintain the variation in resource usage such that it is not more than the positive tolerance value and less than the negative tolerance value.

1. In the Cal table, enter appropriate values to define a Production Smoothing calendar (Cal:Type is 20 ).
2. In the CalPattern table, enter appropriate values to define a pattern for the Production Smoothing calendar. The period specified by the CalPattern:StartDate and CalPattern:EndDate is the production smoothing period for the resource.
3. For the Production Smoothing calendar, in the CalAttribute:Attribute column add an entry for each of the following:
4. l 36 - Band0 Positive Tolerance: In the corresponding CalAttribute:Value column, enter the positive tolerance value for the lowest level band.
5. l 37 - Band1 Positive Tolerance: In the corresponding CalAttribute:Value column, enter the positive tolerance value for band1.
6. l 38 - Band2 Positive Tolerance: In the corresponding CalAttribute:Value column, enter the positive tolerance value for band2.
7. l 39 - Band3 Positive Tolerance: In the corresponding CalAttribute:Value column, enter the positive tolerance value for the highest level band.
8. l 40 - Band0 Negative Tolerance: In the corresponding CalAttribute:Value column, enter the negative tolerance value for the lowest level band.
9. l 41 - Band1 Negative Tolerance: In the corresponding CalAttribute:Value column, enter the negative tolerance value for band1.
10. l 42 - Band2 Negative Tolerance: In the corresponding CalAttribute:Value column, enter the negative tolerance value for band2.
11. l 43 - Band3 Negative Tolerance : In the corresponding CalAttribute:Value column, enter the negative tolerance value for the highest level band.

Note : 39 - Band3 Positive Tolerance and 43 - Band3 Negative Tolerance are not supported in this version.

4. In the Res:ProdSmoothCal column, enter the Production Smoothing calendar name, to associate the calendar with the resource.
5. In the Res:ProdSmoothInitLoad column, enter the initial load on the resource at the start of the smoothing horizon.

