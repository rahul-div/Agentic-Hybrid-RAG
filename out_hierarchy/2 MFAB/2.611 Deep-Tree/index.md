## 2.611 Deep Tree

1. After demands to supplies have been generated, supply orders need to be assigned to independent demand orders. This is done using the Generate Supply and Demand Links process.
- a. Open the Generate Supply and Demand Links process page from the directory.
- b. Select the Option Set that you want to run. See Run processes.
- c. Enter the Start Date and Duration . Durations can be entered as number of days.
- d. Select the Generate Independent Demand Link option to generate independent demand links and populate the IndDmdLink table.
- e. Specify the Push and Pull Threshold . To use the Push/Pull/Cancel feature, set the scheduled supply's ActionAllowedSw to Yes. See Use the Supply and Demand Links Push/Pull/Cancel feature.
- f. Select a predefined scenario against which you want to run the process.
- g. Select a search to specify the data set applicable to this process. See Manage searches.
- h. Click Actions &gt; Run . The system generates the OrderLink and IndDmdLink records (if the Generate Independent Demand Link option is selected) to link supply to demand orders for each SKU that is part of the data selection. The process also updates the OrderLink:Action column with the action (Push/Pull/Cancel) recommended for the respective supply order.

