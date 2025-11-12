## 0.409 Fields and links

Use the top area to select a process to include in a chain and to specify the options you want to associate with it. This area contains the following options:

- l Process Chain Name : Select the process chain to add a process.
- l Process : Select the name of the process to add to the process chain. After you select a process, the values in the Option Set , Search , and Scenario drop-down lists are updated with the appropriate values for the selected process.

- l Option Set : Select the option set to apply to the process when it runs.
- l Search : Select the search to use to filter the data on which the process runs. The list of searches includes those that are appropriate for the primary table associated with the selected process.

Note : The search names are appended with suffixes to show if the search is Public (P) or PublishedTo (PT).

- l Scenario : Select the scenario to associate with the process when it runs.

Note : Search and Scenario are disabled for processes where they are not applicable. For example, these fields are disabled for Custom processes.

- l Node Configuration : Select the required node configuration name for the selected process defined in the process chain. If you do not select any node configuration name, the default node configuration name will be configured with the selected process.
- l Apply : Click Apply to create a row in the lower grid area from the currently specified process and options.

The bottom grid displays the processes already defined in a selected process chain. Each process and its associated options are listed as rows. The order of these rows determines the sequence in which the processes are run in the process chain. The values in the Option Set , Search , and Scenario columns of a row can be edited directly in the grid area. This area contains the following options:

- l Select Process Chain : Select the process chain to open in the grid area.
- l Check boxes : Use the check boxes to select rows before you click Delete .
- l Up and Down : Use Up and Down to change the order of the rows. When the process chain is run, the processes run in the order displayed on this page.
- l Process Name : Identifies the name of each process included in the process chain.
- l Option Set, Search, and Scenario : Define the options associated with the process. You can edit these values by clicking on them in the grid and providing an appropriate value for the associated process.
- l Run : Click Run to initiate the currently selected process chain. The Process Chain Run Status dialog box is displayed, where you can monitor the status of the processes in the chain.

