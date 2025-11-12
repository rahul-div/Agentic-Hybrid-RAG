## 0.1085 Recommend plan orders for scheduled receipts

You can recommend and export a group of planned orders to an external execution system.

1. Open the Recommend Scheduled Receipts process page from the directory.
2. Select the Option Set that you want to run. See Run processes.
3. Select a predefined scenario against which you want to run the process.
4. Select a search to specify the data set applicable to this process. See Manage searches.
5. Click Actions &gt; Run . The external execution system imports the released supply orders, modifies them if necessary, creates production orders and vendor orders, and exports scheduled receipts to Enterprise Supply Planning. The scheduled receipts can then be used as scheduled supplies by the Calculate Master Plan process.

Note : Whenever you import scheduled receipts, ensure that you also import the Resource Load Details and Dependent Demands associated with them. See Import resource loads and Import dependent demand data. Otherwise, the Calculate Master Plan process assigns resources for the supply orders.

