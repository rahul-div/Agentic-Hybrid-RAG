## 0.525 SPARQ

Supports same as other ESP solvers. This is modeled as a Lead Time Efficiency calendar in SPARQ too.

LeadTimeEfficiencyCal is used to model time phased lead times for the production method. For more details, see Define a holiday calendar.

Lead Time efficiency calendar is used to stretch the lead time of the production methods across holidays. In such cases the values of the efficiency calendar would be 1 on the non-holidays and 0 on holidays. The principles followed by the algorithm to determine the start date and end date of the plan order are as follows.

1. If the plan end date is determined by the solver as the first day of the holidays, the plan end date will be reported on that day itself and not moved to the next non-holiday.
2. In case the plan end date is determined by the solver as a holiday but not the first day of the holidays, then the plan end date will be reported on the next non-holiday.
3. If the plan end time is determined by the solver as the first day of the holidays and if the lead time of the last step in the supply method is zero days, then the plan end date will be reported on that day itself and not moved to the next non-holiday.

4. Any resources defined on the last step will be loaded on the first holiday in case capacity is available on that day.
5. If capacity is not available on the holiday, build ahead will be done on the resource if BAL is available. If BAL is not available, then the demand will be delayed.

Build ahead limit should be configured as the max of the holidays configured using efficiency calendar as SPARQ does not support building ahead across holiday calendar and it may get reported as UNPLANNABLE constraint as its not able to plan ahead.

The following are the examples of how the Supply Plan is created and how the resources are loaded in different use cases.

The efficiency calendar is modeled on the production method for SKU DEV\_SET01\_INT6@DEV\_SET01\_ PLANT2. Holidays are on 19th September 2016 and 20th September 2016.

There are 2 Steps each with lead time of 5 days. Step 1 consumes resource DEV\_SET01\_RES24 and Step 2 consumes resource DEV\_SET01\_RES25.

