## 0.904 Set up database to use time-phased forward coverage durations

To set up a database to calculate safety stock using time-phased forward coverage durations, divide SKUs into groups that show similar seasonality and are generally promoted at the same time. For each of these SKU groups, define a template in the SSTemplate table.

After you define the templates you want to use in SSTemplate, create the data for the template in the SSTemplateData table. To specify a time-phased forward coverage duration, enter a value in SSTemplateData:IncCovDur. This value specifies the coverage duration to be added to the value in SKUSafetyStockParam:SSCov. Use SSTemplateData:Eff to define the date when the forward coverage duration takes effect.

Finally, assign SKUs to a template by entering the template name in SKUSafetyStockParam:SSTemplate. For more information on the columns associated with forward coverage duration, refer to the SSTemplate table.

