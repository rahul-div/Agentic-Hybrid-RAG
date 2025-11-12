## 0.906 Generate safety stock orders

After the safety stock value has been determined (using the Field descriptions), you must generate actual safety stock orders to ensure you have enough material on hand. The safety stock orders are generated using the Generate Safety Stock Orders process.

1. Open the Field descriptions from the directory.
2. Select the Option Set that you want to run. See Run processes.
3. Enter the Start Date , Duration , Calendar , and Priority . Durations can be entered as the number of days.
4. Select a predefined scenario against which you want to run the process.
5. Select a search to specify the data set applicable to this process. See Manage searches.
6. Click Actions &gt; Run . The process updates the StockOrder and StockOrderStatus tables with generated safety stock orders.

