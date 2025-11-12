## 0.397 Run a process

Note : To run a process, you must have access to the process.

1. Open the Process page for the process to run.
2. Select an option set from the Choose Option Set drop-down list.

3. Verify that the option set parameters are set correctly for this process run.
4. Click Run with to select a saved search to run the process. To select multiple searches, see Manage searches.
5. Click Run . Changes made to the option set are saved before the process is run. The Job Status page is displayed with the status of the process.

Add or edit custom process pages to directory Before you can run a custom process, you must add it to your Directory.

1. Create a new Directory entry.
2. Select Custom Processes in the Type drop-down list. The Additional Properties for Custom Processes pane is displayed.
3. Enter the Process name .
4. Select the type (command-line or stored function) from the Process type drop-down list.

Note : To run a stored function as a custom process, the following conditions must be met:

- l Application schema owner must have CREATE PUBLIC SYNONYM privileges.
- l WWFschema manager must have run privileges on the stored function.
5. Enter the External command .
6. Select the delimiter used to distinguish the parameters from the External command delimiter drop-down list.
7. Enter a time duration in seconds in the Process timeout field after which the process must terminate.
8. Select Participate in process chain to make the custom process available to process chains.
9. Click Done .

