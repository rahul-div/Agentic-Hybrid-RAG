## 0.636 LPOpt

To enable factorization, perform the following:

1. Enter equal priority for all supply methods that must meet demands in a specified proportion.
2. Enter a value (value other than 1), based on the split, in the Factor or SplitFactor columns.
3. In the Define Optimization Goals process page, after you enter the Independent Demand objectives, enter the Respect proportional usage by factor objective, for the solver to consider the proportional factors when the Generate Master Plan (LpOpt) process is run.

Typically, the factors specified are applied to the demands in every LPOpt bucket in the planning horizon. You can specify a cumulative horizon for factorization. In this case, over the duration specified as the cumulative horizon, the solver ensures that the total demand quantity met by each method adheres to the factors defined.

To enable cumulative factorization, perform the following:

1. Enter equal priority for all supply methods.
2. Enter a non-default value (value other than 1), based on the split, in the Factor or SplitFactor columns.

Note : When you define a calendar for the cumulative horizon, ensure that Cal:RollingSw is 0 and Cal:PatternSw is 1 .

3. In the Cal table, define a Reporting calendar to specify the cumulative horizon (Cal:Type is 3 ).
4. In the CalPattern table, define a pattern for the calendar.

Note : You can define patterns that can be used for evaluations every week, month, year, or once in a certain number of days.

5. In CalAttribute:Attribute, enter 4 - Reporting Period .
6. In the Define Optimization Goals process page, after you enter the Independent Demand objectives, enter the Meet proportional usage ratios cumulatively across buckets objective, for the solver to consider the proportional factors across the cumulative horizon, when the Generate Master Plan (LpOpt) process is run.
7. In the Generate Master Plan (LPOpt) process page, select the Cumulative Calendar Name check box. The drop-down list is enabled. Select the calendar in which the cumulative horizon that must be applied is specified.

