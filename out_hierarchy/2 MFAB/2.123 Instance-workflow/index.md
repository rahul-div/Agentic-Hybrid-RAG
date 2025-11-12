## 2.123 Instance workflow

1. When you set up data, define the inputs for instance support.
2. Create an instance enabled search as follows:
- a. In the Add Search page, from the Primary Table drop-down list, select an instance enabled table.
- b. In the Criteria Type field, select Column .
- c. From the Table drop-down list, select an instance enabled table.
- d. From the Column drop-down list, select EnableOpt . Under Values , Instance is displayed.
- e. From the Operator drop-down list, select = .
- f. Under Values , select Instance .
- g. Click Add Search Criteria . In the Search Criteria area, the created search criterion is displayed.

Note : See Create searches.

Note : To view the SQL statement of the created search, click Preview SQL . In this case, the SQL statement is &lt; TableName &gt;.ENABLEOPT = 'Instance' .

- h. Click Done . The instance enabled search is created.
3. In the Application Header, from the Instance drop-down list, select SCPO Instance . A drop-down list with all instances defined in the application is displayed.
4. Select an instance.

Note : If you select DEFAULT , the instances defined are ignored and records are filtered based only on the values selected in the Scenario and Search drop-down lists.

5. To view the table records specific to a selected instance, in the Flexible Editor or Compound Workspace, perform the following tasks:

