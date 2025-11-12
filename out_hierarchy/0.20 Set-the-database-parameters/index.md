## 0.20 Set the database parameters

Initial database setup is usually performed as part of the installation of the SCPO applications. A key part of this setup is the definition of global parameters that apply to the forecast and plan calculations. When you create the database, these parameters are set to a default value in the DBParam table.

These parameters include the following information:

- l Database name, number, and description.
- l The default demand calendar, minimum required history, and minimum model duration used by Demand, as well as an outlier option that defines how Demand can process outliers and options for running the Reconciliation process.
- l Definition of when the fiscal year starts.

You must evaluate these defaults and adjust the parameters as necessary before you begin using the database. After the parameters are set, they are rarely changed. For instructions on editing the DBParam table, see Modify data through Flexible Editor.

Note : Some database parameters require you to restart the server if you change the values.

